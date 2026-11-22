#!/usr/bin/env python3
"""One CPU-only local Ollama OCR request on ONE validated private crop.

Use only a previously operator-approved crop session. No cloud access,
downloads, database saves, image writes, or automatic corrections.
Text is hidden by default; --show-text exposes the PRIVATE OCR result
only in the user's own terminal (CNIC digits remain masked).
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import socket
import sys
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from ollama_vision_cnic_offline import (
    ALLOWED_MODELS, FIELDS, HOST, URDU_KEYS, assessment, find_images,
    installed_models, local_request, make_prompt, parse_vision_text,
    sanitize_display,
)
from ollama_vision_failure_triage import decode_error_data, safe_error_facts


def cpu_crop_payload(field: str, model: str, image_bytes: bytes) -> dict:
    """Use minimal options matching the confirmed CPU synthetic success."""
    if field not in dict(FIELDS):
        raise ValueError("Unknown or unapproved CNIC crop role")
    if model not in ALLOWED_MODELS:
        raise ValueError("Only approved local vision model tags")
    if not 10 <= len(image_bytes) <= 8_000_000:
        raise ValueError("Empty or oversized private crop")
    if not (image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            or image_bytes.startswith(b"\xff\xd8\xff")):
        raise ValueError("Only PNG/JPEG operator-approved crops accepted")
    return {
        "model": model,
        "messages": [{
            "role": "user",
            "content": make_prompt(field),
            "images": [base64.b64encode(image_bytes).decode("ascii")],
        }],
        "stream": False,
        "keep_alive": "5m",
        # Crucially: num_gpu=0. Do not inject think/num_ctx/top_k;
        # the known-good synthetic CPU request needed no such options.
        "options": {
            "num_gpu": 0,
            "num_predict": 160 if field in URDU_KEYS else 80,
            "temperature": 0,
        },
    }


def run_single_cpu_crop(
    field: str, model: str, timeout_seconds: int = 150,
    show_text: bool = False, *, opener=None,
    selected_paths: dict[str, Path] | None = None, output=print,
) -> bool:
    """A single validated crop, one local HTTP POST; no retries/writes."""
    if field not in dict(FIELDS) or model not in ALLOWED_MODELS:
        raise ValueError("Unsupported field or local model")
    if not 10 <= timeout_seconds <= 300:
        raise ValueError("Timeout must be 10..300 seconds")
    requester = opener or build_opener(ProxyHandler({}))
    installed = installed_models(local_request(
        "/api/tags", timeout=5, opener=requester,
    ))
    if model not in installed:
        output("LOCAL MODEL NOT INSTALLED; no private crop opened.")
        return False
    scope = "back" if field in URDU_KEYS else "front"
    paths = selected_paths if selected_paths is not None else find_images(scope=scope)
    if field not in paths:
        output("VALIDATED CROP ROLE NOT FOUND; nothing processed.")
        return False
    # Read ONLY the selected role's photo bytes. The existing manifest
    # validation prevents accidentally taking a whole card/other role.
    photo_bytes = paths[field].read_bytes()
    payload = cpu_crop_payload(field, model, photo_bytes)
    output("=== OFFLINE CPU-ONLY SINGLE CNIC CROP ===")
    output("Field:", dict(FIELDS)[field])
    output("LOCAL Ollama model:", model)
    output("One private crop stays on PC; inference only via 127.0.0.1:11434.")
    output("num_gpu=0 for this request; no OCR saves or production changes.")
    output("Private name/address OCR hidden unless --show-text was selected.")
    req = Request(
        HOST + "/api/chat", data=json.dumps(payload).encode("utf-8"),
        method="POST", headers={"Content-Type": "application/json"},
    )
    t0 = perf_counter()
    try:
        with requester.open(req, timeout=timeout_seconds) as response:
            body = response.read(2_000_000)
        reply = json.loads(body.decode("utf-8"))
    except HTTPError as exc:
        facts = decode_error_data(exc.read(8192), exc.code)
        output(
            f"SINGLE_CROP_FAILED: HTTP={facts['http_status']} "
            f"class={facts['category']} "
            f"clues={','.join(facts['signals']) or 'NONE'}"
        )
        return False
    except (TimeoutError, socket.timeout):
        output(f"SINGLE_CROP_FAILED: TIMEOUT after {timeout_seconds}s")
        return False
    except URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            output(f"SINGLE_CROP_FAILED: TIMEOUT after {timeout_seconds}s")
        else:
            output("SINGLE_CROP_FAILED: LOCAL_TRANSPORT_ERROR")
        return False
    except (ValueError, UnicodeError, OSError):
        output("SINGLE_CROP_FAILED: BAD_LOCAL_RESPONSE_OR_CONNECTION")
        return False

    if not isinstance(reply, dict):
        output("SINGLE_CROP_FAILED: INVALID_RESPONSE_SHAPE")
        return False
    if isinstance(reply.get("error"), str) and reply["error"]:
        facts = safe_error_facts(200, reply["error"])
        output("SINGLE_CROP_FAILED: LOCAL_ERROR class=" + facts["category"])
        return False
    try:
        text, server_seconds = parse_vision_text(reply)
    except ValueError:
        output("SINGLE_CROP_FAILED: MODEL_DID_NOT_RETURN_TEXT")
        return False
    elapsed = perf_counter() - t0
    if not text.strip():
        output(f"SINGLE_CROP_EMPTY: elapsed={elapsed:.2f}s; response_chars=0")
        output("No content accepted; no database/production save.")
        return False
    report = assessment(field, text)
    output(
        f"SINGLE_CROP_OK: elapsed={elapsed:.2f}s; "
        f"server_seconds={server_seconds}; response_chars={len(text)}; "
        f"15s_target={'MET' if elapsed <= 15 else 'EXCEEDED'}"
    )
    if field == "cnic":
        output("CNIC FORMAT ONLY (NOT verified):", report["cnic_format_only"])
    if field in URDU_KEYS:
        output("Urdu script detected:", report["urdu_script_detected"])
    output("Uncertain characters flagged:", report["has_uncertain_marker"])
    output("OCR:", sanitize_display(field, text, show_text))
    output("UNVERIFIED against original image; no database/production save.")
    return bool(text.strip())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CPU-only Qwen3-VL local inference on ONE validated CNIC crop"
    )
    parser.add_argument("--field", choices=[key for key, _ in FIELDS], required=True)
    parser.add_argument("--model", choices=ALLOWED_MODELS,
                        default="qwen3-vl:2b-instruct")
    parser.add_argument("--timeout", type=int, default=150)
    parser.add_argument("--show-text", action="store_true",
                        help="Show private name/Urdu address locally; CNIC digits masked")
    args = parser.parse_args()
    try:
        return 0 if run_single_cpu_crop(
            args.field, args.model, args.timeout, args.show_text,
        ) else 2
    except (OSError, ValueError, RuntimeError) as exc:
        print("SINGLE_CROP_FAILED: " + type(exc).__name__
              + " (private paths and text suppressed)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
