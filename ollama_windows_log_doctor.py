#!/usr/bin/env python3
"""READ-ONLY Ollama Windows server.log doctor after vision-only HTTP 500.

No CNIC, crop, image, model weights, Git data or production files read.
Reads ONLY user/registered Ollama Windows server logs, and prints only
safe classifications, counts, timestamps, and short SHA256 fingerprints.
NEVER echo raw log lines: they can contain paths, user names or prompts.
No requests to network, no subprocess, no services restarted/changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import re
import sys

SERVER_LOG_NAME = re.compile(r"^server(?:-[0-9]+)?\.log$", re.I)
TIME_RE = re.compile(
    r"\btime=([0-9]{4}-[0-9]{2}-[0-9]{2}T"
    r"[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})?)"
)
# Patterns must be sufficiently specific to avoid classifying unrelated
# user content (which is NEVER printed) as a runtime root cause.
EVENT_SIGNATURES = (
    ("OUT_OF_MEMORY",
     ("out of memory", "out-of-memory", "insufficient memory",
      "not enough memory", "failed to allocate", "could not allocate",
      "memory allocation failed", "ggml_backend_cuda_buffer_type_alloc_buffer")),
    ("VISION_ENCODER",
     ("mmproj", "projector", "vision encoder", "image encoder",
      "image decode", "failed to decode image", "unsupported image",
      "image input", "image processing", "vision tower")),
    ("RUNNER_EXIT",
     ("runner process has terminated", "runner exited", "runner terminated",
      "runner has unexpectedly stopped", "forcibly closed",
      "wsarecv", "connection reset by peer", "exit status",
      "signal: aborted", "runner process exited")),
    ("MODEL_LOAD",
     ("error loading model", "failed to load model", "could not load model",
      "unable to load model", "do load request", "load failed",
      "model load failed", "failed to initialize model")),
    ("GPU_DRIVER",
     ("cuda error", "vulkan error", "rocm error", "gpu memory",
      "device unavailable", "gpu driver", "failed to initialize gpu",
      "gpu discovery failure")),
    ("IMAGE_FORMAT",
     ("invalid base64", "invalid image", "malformed image",
      "image format not supported", "failed to decode image")),
    ("REQUEST_OPTIONS",
     ("unsupported option", "invalid option", "num_ctx",
      "context length exceeded", "context window exceeded",
      "invalid parameter", "context allocation")),
    ("MODEL_FORMAT",
     ("unsupported architecture", "unsupported model",
      "unexpected tensor", "unknown model architecture",
      "invalid gguf", "unsupported tensor")),
    ("FILE_ACCESS",
     ("access is denied", "permission denied", "failed to open file",
      "no such file or directory")),
)
LOG_ERROR_SIGNAL = re.compile(
    r"\blevel=(?:ERROR|WARN)\b|\b500\b|\berror=|\bfailed\b|"
    r"\bpanic\b|\bfatal\b",
    re.I,
)


def classify_line(line: str) -> tuple[str, ...]:
    normalized = line.lower()
    return tuple(
        label for label, patterns in EVENT_SIGNATURES
        if any(pattern in normalized for pattern in patterns)
    )


def safe_event(line: str, *, now: datetime, hours: int) -> dict | None:
    """No raw line or paths escape. Ignore dated events outside window."""
    if not isinstance(line, str) or not 1 <= hours <= 168:
        raise ValueError("Bad log entry or recent-hours value")
    found = TIME_RE.search(line)
    timestamp = None
    if found:
        try:
            timestamp = datetime.fromisoformat(
                found.group(1).replace("Z", "+00:00")
            )
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=now.tzinfo)
            if not now - timedelta(hours=hours) <= timestamp <= now + timedelta(minutes=5):
                return None
        except ValueError:
            timestamp = None
    if not LOG_ERROR_SIGNAL.search(line):
        return None
    kinds = classify_line(line)
    severity_match = re.search(r"\blevel=(ERROR|WARN|INFO|DEBUG)\b", line, re.I)
    severity = (
        severity_match.group(1).upper()
        if severity_match else "UNSPECIFIED"
    )
    return {
        "when": timestamp.astimezone(now.tzinfo).strftime("%H:%M:%S") if timestamp else "UNKNOWN_TIME",
        "severity": severity,
        "categories": kinds if kinds else ("UNCLASSIFIED_SERVER_EVENT",),
        "fingerprint": hashlib.sha256(
            line.encode("utf-8", errors="replace")
        ).hexdigest()[:12],
    }


def read_tail(path: Path, *, limit_bytes: int = 2_000_000) -> list[str]:
    """Bound memory and minimize viewing unrelated historical log content."""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        end = handle.tell()
        count = min(end, limit_bytes)
        handle.seek(end - count)
        data = handle.read(count)
    if end > count:
        # The first line may be truncated mid-prompt; discard it.
        data = data.split(b"\n", 1)[-1]
    return data.decode("utf-8", errors="replace").splitlines()


def registered_install_parents() -> list[Path]:
    if sys.platform != "win32":
        return []
    try:
        import winreg
    except ImportError:
        return []
    registry_roots = (
        (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    bases = []
    for root, keypath in registry_roots:
        try:
            with winreg.OpenKey(root, keypath) as key:
                index = 0
                while True:
                    try:
                        name = winreg.EnumKey(key, index)
                    except OSError:
                        break
                    index += 1
                    try:
                        with winreg.OpenKey(key, name) as sub:
                            title = str(winreg.QueryValueEx(sub, "DisplayName")[0])
                            if "ollama" not in title.lower():
                                continue
                            install = str(winreg.QueryValueEx(sub, "InstallLocation")[0]).strip('" ').rstrip("\\/")
                            if not install:
                                continue
                            path = Path(install)
                            # .../AppData/Local/Programs/Ollama -> .../AppData/Local
                            if path.name.lower() == "ollama" and path.parent.name.lower() == "programs":
                                bases.append(path.parent.parent)
                    except (OSError, ValueError):
                        continue
        except OSError:
            continue
    return bases


def candidate_log_directories(
    localappdata: str | None, registered: list[Path] | None = None,
) -> list[Path]:
    bases = ([Path(localappdata)] if localappdata else [])
    bases.extend(registered if registered is not None else registered_install_parents())
    bases.append(Path.home() / "AppData" / "Local")
    dirs, seen = [], set()
    for root in bases:
        if not root.is_absolute():
            continue
        target = root / "Ollama"
        normalized = str(target).lower()
        if normalized not in seen:
            seen.add(normalized)
            dirs.append(target)
    return dirs


def list_server_logs(dirs: list[Path]) -> list[Path]:
    results = []
    for folder in dirs:
        try:
            children = folder.iterdir()
            for item in children:
                if (
                    SERVER_LOG_NAME.fullmatch(item.name)
                    and item.is_file() and not item.is_symlink()
                ):
                    results.append(item)
        except OSError:
            continue
    return sorted(results, key=lambda path: path.stat().st_mtime, reverse=True)


def summarize_logs(logfiles: list[Path], *, hours: int,
                   now: datetime | None = None, output=print) -> int:
    if not 1 <= hours <= 168:
        raise ValueError("recent-hours out of range")
    now = now or datetime.now().astimezone()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    output("=== OLLAMA WINDOWS VISION ERROR / READ-ONLY LOG DOCTOR ===")
    output("Sensitive paths and raw log text NEVER displayed or uploaded.")
    output(f"Checked log files: {len(logfiles)}, recent window: {hours} hours")
    if not logfiles:
        output("NO_SERVER_LOG_FOUND: Ollama may be running under another account")
        output("Check manually via Windows Explorer: %LOCALAPPDATA%\\Ollama")
        return 2
    events = []
    for logfile in logfiles[:8]:
        try:
            lines = read_tail(logfile)
        except (OSError, PermissionError):
            continue
        for line in lines:
            event = safe_event(line, now=now, hours=hours)
            if event:
                events.append(event)
    counts = Counter(label for ev in events for label in ev["categories"])
    output("Recent diagnostic events:", len(events))
    for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        output(f"  SIGNAL {label}: {count}")
    for event in events[-12:]:
        output(
            f"  {event['when']} severity={event['severity']} "
            f"categories={','.join(event['categories'])} "
            f"fingerprint={event['fingerprint']}"
        )
    if not events:
        output("NO_RECENT_ERROR_EVENT: log may be stale or server started in console")
        output("Do not infer a cause from missing log details.")
    output("No service changes, image reads, model downloads or production updates.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Privacy-safe read-only Ollama Windows recent error classifier"
    )
    parser.add_argument("--recent-hours", type=int, default=24)
    args = parser.parse_args()
    try:
        dirs = candidate_log_directories(os.environ.get("LOCALAPPDATA"))
        return summarize_logs(list_server_logs(dirs), hours=args.recent_hours)
    except Exception as exc:
        print("LOG DOCTOR FAILED: " + type(exc).__name__
              + " (paths and raw logs suppressed)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
