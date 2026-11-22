#!/usr/bin/env python3
"""Private offline Ollama vision OCR: FRONT 3 fields + BACK 4 Urdu text lines.

Images are read from EXISTING operator-selected private crop sessions.
HTTP requests go ONLY to 127.0.0.1:11434, with proxies DISABLED.
Allowed LOCAL vision models only (never *-cloud). No model downloads,
no cloud inference, no file or database writes, no automatic corrections.
Ollama output is untrusted OCR hypotheses: names, numerals, addresses
must be inspected against the original printed images.

Requires Ollama >=0.12.7 for qwen3-vl, with an image-capable model
previously installed via explicit local CLI `ollama pull`.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from easyocr_front_second_opinion import (
    latest_front_session, validate_front_session,
)
from front_ppocrv5_english_onnx import parse_cnic
from six_box_geo_ocr import latest_complete_session, validate_session

HOST = "http://127.0.0.1:11434"
ALLOWED_MODELS = ("qwen3-vl:2b-instruct", "qwen3-vl:4b", "qwen2.5vl:3b")
FIELDS = (
    ("name", "FRONT NAME"),
    ("father", "FRONT FATHER NAME"),
    ("cnic", "FRONT 13-DIGIT CNIC"),
    ("current_1", "BACK CURRENT ADDRESS first Urdu text line"),
    ("current_2", "BACK CURRENT ADDRESS second Urdu text line including Chak"),
    ("permanent_1", "BACK PERMANENT ADDRESS first Urdu text line"),
    ("permanent_2", "BACK PERMANENT ADDRESS second Urdu text line including Chak"),
)
URDU_KEYS = {"current_1", "current_2", "permanent_1", "permanent_2"}


def fields_for_scope(scope: str) -> list[str]:
    if scope not in ("all", "front", "back"):
        raise ValueError("Expected scope all, front or back")
    return [
        key for key, _ in FIELDS
        if scope == "all" or
        (scope == "front" and key not in URDU_KEYS) or
        (scope == "back" and key in URDU_KEYS)
    ]


def find_images(*, scope: str, front: Path | None = None,
                back: Path | None = None) -> dict[str, Path]:
    """Construct paths from validated manifests; never trust JSON paths."""
    needed = fields_for_scope(scope)
    found = {}
    if any(field not in URDU_KEYS for field in needed):
        source = front if front is not None else latest_front_session()
        all_front = validate_front_session(source)
        found.update(all_front)
    if any(field in URDU_KEYS for field in needed):
        source = back if back is not None else latest_complete_session()
        six = validate_session(source)
        found.update({
            "current_1": six[1], "current_2": six[2],
            "permanent_1": six[4], "permanent_2": six[5],
        })
    return {field: found[field] for field in needed}


def make_prompt(field: str) -> str:
    if field in ("name", "father"):
        return (
            "You are doing literal OCR on ONE cropped line of a Pakistani "
            "identity document, for local research. Read the printed ENGLISH "
            "letters EXACTLY, preserving order, capitalization, and spaces. "
            "Do NOT complete missing letters from common names; do NOT "
            "correct names. If you cannot read a character, write ?. "
            "Output JUST the transcription, no preface or explanations."
        )
    if field == "cnic":
        return (
            "Transcribe ONLY the visible printed identity number from this "
            "small cropped image, exactly as printed. Preserve each visible "
            "digit and dash, in order. Do NOT infer missing digits, do NOT "
            "invent separators, do NOT use name or regional knowledge. "
            "For a genuinely unreadable digit write ?. "
            "Return only the transcription, without headings or explanation."
        )
    if field in URDU_KEYS:
        return (
            "یہ پاکستان کے شناختی کارڈ کے پتے کی صرف ایک چھوٹی تصویری سطر ہے۔ "
            "تصویر میں موجود اردو عبارت کو حرف بہ حرف بعینہٖ نقل کریں۔ "
            "اردو رسم الخط میں جواب دیں، انگریزی ترجمہ یا رومن اردو نہ لکھیں۔ "
            "چک نمبر، ہندسے، گاؤں، ڈاک خانہ، تحصیل، ضلع کا اندازہ مت لگائیں۔ "
            "غلط املا خود بخود درست نہ کریں اور نہ ہی دوسرے پتے سے نقل کریں۔ "
            "جو حرف واضح نہ ہو وہاں ؟ لکھ دیں۔ صرف تصویر کا متن لکھیں۔"
        )
    raise ValueError("Unknown OCR field")


def make_chat_payload(field: str, *, model: str, image_bytes: bytes,
                      num_predict: int = 128) -> dict:
    if model not in ALLOWED_MODELS:
        raise ValueError("Only supported LOCAL Ollama vision model tags allowed")
    if not 10 <= num_predict <= 512:
        raise ValueError("num_predict must be between 10 and 512")
    if not image_bytes or len(image_bytes) > 8_000_000:
        raise ValueError("Invalid crop image bytes")
    return {
        "model": model,
        "messages": [{
            "role": "user", "content": make_prompt(field),
            "images": [base64.b64encode(image_bytes).decode("ascii")],
        }],
        "stream": False,
        "think": False,
        "keep_alive": "5m",
        "options": {
            "temperature": 0, "top_k": 1,
            "num_ctx": 2048, "num_predict": num_predict,
        },
    }


def local_request(endpoint: str, payload: dict | None = None,
                  timeout: float = 90.0, opener=None) -> dict:
    """ONLY loopback URL, no HTTP proxy, no API URL from user input."""
    if endpoint not in ("/api/tags", "/api/version", "/api/chat"):
        raise ValueError("Unexpected Ollama HTTP endpoint")
    if not 1 <= timeout <= 600:
        raise ValueError("Invalid timeout")
    requester = opener or build_opener(ProxyHandler({}))
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        HOST + endpoint, data=body,
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    try:
        with requester.open(request, timeout=timeout) as response:
            raw = response.read(2_000_000)
    except HTTPError as exc:
        raise RuntimeError(
            f"Local Ollama returned HTTP {exc.code} (no private text printed)"
        ) from None
    except URLError as exc:
        raise ConnectionError(
            "Cannot connect to LOCAL Ollama service at 127.0.0.1:11434. "
            "Start Ollama on Windows first."
        ) from None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("Invalid JSON from local Ollama") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Unexpected local Ollama response format")
    if parsed.get("error"):
        raise RuntimeError("Local Ollama returned an error; inspect installation/model")
    return parsed


def installed_models(tags: dict) -> set[str]:
    models = tags.get("models", [])
    if not isinstance(models, list):
        raise ValueError("Invalid local models list")
    return {
        x.get("model", x.get("name"))
        for x in models
        if isinstance(x, dict) and isinstance(x.get("model", x.get("name")), str)
    }


def parse_vision_text(response: dict) -> tuple[str, float | None]:
    message = response.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("Model response missing text content")
    raw = message["content"].strip()
    duration = response.get("total_duration")
    server_seconds = (
        round(duration / 1e9, 3)
        if isinstance(duration, (int, float)) and duration >= 0 else None
    )
    return raw, server_seconds


def assessment(field: str, raw: str) -> dict:
    """Conservative format flags; never normalize/copy/correct extracted text."""
    base = {
        "field": field, "empty": not bool(raw.strip()),
        "human_review_required": True,
        "auto_approved": False, "allowed_to_save_production": False,
    }
    if field == "cnic":
        base["cnic_format_only"] = parse_cnic(raw)["format_5_7_1_or_13_digits"]
        base["has_uncertain_marker"] = "?" in raw or "؟" in raw
    elif field in URDU_KEYS:
        base["urdu_script_detected"] = bool(re.search(r"[\u0600-\u06ff]", raw))
        base["has_uncertain_marker"] = "?" in raw or "؟" in raw
    else:
        base["has_uncertain_marker"] = "?" in raw or "؟" in raw
    return base


def mask_id(raw: str) -> str:
    """CNIC digits must not appear even with --show-text."""
    return re.sub(r"[0-9\u0660-\u0669\u06f0-\u06f9]", "X", raw)


def sanitize_display(field: str, raw: str, show_text: bool) -> str:
    if not show_text:
        return "[PRIVATE OCR HIDDEN - use --show-text locally for names/Urdu]"
    if field == "cnic":
        return mask_id(raw)
    return raw


def inspect_local(model: str) -> set[str]:
    print("=== OFFLINE OLLAMA VISION PREFLIGHT ===")
    print("Only loopback (127.0.0.1:11434); proxy disabled.")
    print("No private image transmitted in --doctor.")
    version = local_request("/api/version")
    print("Ollama version:", version.get("version", "unknown"))
    tags = installed_models(local_request("/api/tags"))
    local = sorted(x for x in tags if x in ALLOWED_MODELS)
    print("Installed allowed local vision models:", ", ".join(local) or "[none]")
    if model not in tags:
        print("REQUESTED MODEL NOT INSTALLED:", model)
        print("Download PUBLIC model explicitly once: ollama pull " + model)
    return tags


def run_scan(*, scope: str, model: str, front: Path | None,
             back: Path | None, show_text: bool,
             target_seconds: float, timeout_seconds: float,
             opener=None) -> int:
    # Refuse missing models BEFORE accessing source CNIC crops.
    if model not in ALLOWED_MODELS:
        raise ValueError("Cloud/unapproved model prohibited")
    local = installed_models(
        local_request("/api/tags", opener=opener)
    )
    if model not in local:
        raise FileNotFoundError(
            "Selected local vision model is not installed. Run ollama pull " + model
        )
    paths = find_images(scope=scope, front=front, back=back)
    print("=== LOCAL VISION CNIC OCR: 3 FRONT + 4 URDU BACK TEXT LINES ===")
    print("Only installed local Ollama model:", model)
    print("Images remain on PC; sent only to local Ollama loopback service.")
    print("Both current/permanent addresses stay independent.")
    print(f"Target={target_seconds:.0f}s per crop (NOT guaranteed); "
          f"request timeout={timeout_seconds:.0f}s per crop.")
    print("No model downloads during scan. No OCR save/auto-correction.")
    starts = perf_counter()
    for field, desc in FIELDS:
        if field not in paths:
            continue
        print("\n[" + desc + "]")
        image_path = paths[field]
        payload = make_chat_payload(
            field, model=model, image_bytes=image_path.read_bytes(),
            num_predict=160 if field in URDU_KEYS else 90,
        )
        t0 = perf_counter()
        try:
            result = local_request(
                "/api/chat", payload, timeout_seconds, opener
            )
            elapsed = perf_counter() - t0
            raw, server_s = parse_vision_text(result)
            verdict = assessment(field, raw)
            print(f"  Local request: {elapsed:.1f}s; Ollama server={server_s}s; "
                  f"OCR output characters={len(raw)}.")
            print("  TARGET:", "MET" if elapsed <= target_seconds else "EXCEEDED")
            if field == "cnic":
                print("  13-digit / 5-7-1 FORMAT ONLY:", verdict["cnic_format_only"])
            if field in URDU_KEYS:
                print("  Urdu-script detected:", verdict["urdu_script_detected"])
            print("  OCR:", sanitize_display(field, raw, show_text))
            print("  UNVERIFIED; original-image review required. NO AUTO SAVE.")
        except (TimeoutError, ConnectionError, ValueError, RuntimeError, OSError) as exc:
            # Do not print OCR text or base64 from errors.
            print(f"  LOCAL MODEL ERROR ({type(exc).__name__}); "
                  "no data automatically accepted.")
            print("  STOPPED AFTER FIRST FAILURE to avoid repeated 90-second requests.")
            print("  NEXT: run synthetic-only ollama_vision_runtime_probe.py to classify cause.")
            return 2
    print(f"\nFinished seven-field optional OCR benchmark in "
          f"{perf_counter()-starts:.1f}s. "
          "This is NOT a verified identity or address.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Offline Ollama CNIC OCR, English front + Urdu current/permanent"
    )
    p.add_argument("--doctor", action="store_true", help="Check local service/models; NO images")
    p.add_argument("--model", choices=ALLOWED_MODELS, default=ALLOWED_MODELS[0])
    p.add_argument("--scope", choices=("all", "front", "back"), default="all")
    p.add_argument("--front-session", type=Path)
    p.add_argument("--back-session", type=Path)
    p.add_argument("--show-text", action="store_true",
                   help="Print PRIVATE English names and Urdu address to LOCAL terminal")
    p.add_argument("--target-seconds", type=float, default=15.0)
    p.add_argument("--timeout-seconds", type=float, default=90.0)
    args = p.parse_args()
    if not 1 <= args.target_seconds <= 600:
        p.error("target-seconds must be 1..600")
    if not 1 <= args.timeout_seconds <= 600:
        p.error("timeout-seconds must be 1..600")
    try:
        if args.doctor:
            inspect_local(args.model)
            return 0
        return run_scan(
            scope=args.scope, model=args.model, front=args.front_session,
            back=args.back_session, show_text=args.show_text,
            target_seconds=args.target_seconds,
            timeout_seconds=args.timeout_seconds,
        )
    except (ValueError, OSError, RuntimeError, ConnectionError) as exc:
        print(
            "LOCAL VISION OCR ERROR: " + str(exc)
            if isinstance(exc, FileNotFoundError) else
            "LOCAL VISION OCR ERROR: " + type(exc).__name__ +
            " (no private OCR content printed)",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
