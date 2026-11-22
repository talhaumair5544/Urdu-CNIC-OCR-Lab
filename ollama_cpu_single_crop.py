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
from io import BytesIO
import json
import re
from pathlib import Path
import socket
import sys
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image, ImageEnhance, UnidentifiedImageError

from ollama_vision_cnic_offline import (
    ALLOWED_MODELS, FIELDS, HOST, URDU_KEYS, assessment, find_images,
    installed_models, local_request, make_prompt, parse_vision_text,
    sanitize_display,
)
from ollama_vision_failure_triage import decode_error_data, safe_error_facts


def prepare_visual_crop(image_bytes: bytes, upscale: int) -> tuple[bytes, tuple[int,int],tuple[int,int]]:
    """Optional in-RAM interpolation only. Never alter the original private crop.

    Enlarging cannot reconstruct illegible strokes. It is a controlled
    readability experiment, not automatic spelling correction or OCR proof.
    """
    if upscale not in (1, 2):
        raise ValueError("Upscale must be 1 or 2")
    with Image.open(BytesIO(image_bytes)) as image:
        if image.format not in ("PNG", "JPEG"):
            raise ValueError("Only PNG or JPEG approved")
        w, h = image.size
        if w < 8 or h < 8 or w * h > 8_000_000:
            raise ValueError("Unsafe source crop dimensions")
        if upscale == 1:
            return image_bytes, (w,h), (w,h)
        enhanced = image.convert("RGB").resize(
            (w*upscale,h*upscale), Image.Resampling.LANCZOS
        )
        # Mild contrast only. No fabricated text or secondary OCR correction.
        enhanced = ImageEnhance.Contrast(enhanced).enhance(1.15)
        buffer = BytesIO()
        enhanced.save(buffer, format="PNG", optimize=True)
        result = buffer.getvalue()
        if len(result) > 8_000_000:
            raise ValueError("Enhanced crop exceeds safe upload bound")
        return result, (w,h), enhanced.size


def has_repetition_loop(raw: str) -> bool:
    """Conservative detector for sequential repeated phrases from generative OCR.

    This is a REJECTION heuristic, never a spelling correction.
    A phrase repeated non-consecutively can be valid; don't reject that.
    """
    words = re.findall(r"\w+", raw, flags=re.UNICODE)
    for width, minimum in ((2, 3), (3, 3), (1, 4)):
        count = width * minimum
        for start in range(len(words) - count + 1):
            segment = words[start:start + width]
            if width == 1 and len(segment[0]) < 3:
                continue
            if all(
                words[start + width * j:start + width * (j + 1)] == segment
                for j in range(1, minimum)
            ):
                return True
    return False


def cpu_crop_payload(field: str, model: str, image_bytes: bytes,
                     anti_repeat: bool = False) -> dict:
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
    prompt = make_prompt(field)
    if anti_repeat:
        if field in URDU_KEYS:
            prompt += (
                " صرف ایک بار اسی تصویری سطر کا متن لکھیں۔ "
                "کسی لفظ یا فقرے کو مت دہرائیں۔ "
                "اگر پوری سطر واضح نہیں تو صرف واضح حروف لکھیں اور غیر واضح جگہ ؟ لگائیں۔"
            )
        else:
            prompt += (
                " One transcription only. Do not repeat a word or phrase. "
                "Use ? for unreadable characters; never guess."
            )
    options = {
        "num_gpu": 0,
        "num_predict": (96 if anti_repeat else 160) if field in URDU_KEYS else 80,
        "temperature": 0,
    }
    if anti_repeat:
        # Experimental request-local decoding settings; base CPU path unchanged.
        options["repeat_penalty"] = 1.18
        options["repeat_last_n"] = 64
    return {
        "model": model,
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": [base64.b64encode(image_bytes).decode("ascii")],
        }],
        "stream": False,
        "keep_alive": "5m",
        "options": options,
    }


def run_single_cpu_crop(
    field: str, model: str, timeout_seconds: int = 150,
    show_text: bool = False, *, opener=None,
    selected_paths: dict[str, Path] | None = None, output=print,
    upscale: int = 1, anti_repeat: bool = False,
) -> bool:
    """A single validated crop, one local HTTP POST; no retries/writes."""
    if field not in dict(FIELDS) or model not in ALLOWED_MODELS:
        raise ValueError("Unsupported field or local model")
    if not 10 <= timeout_seconds <= 300:
        raise ValueError("Timeout must be 10..300 seconds")
    if upscale not in (1, 2):
        raise ValueError("Upscale must be 1 or 2")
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
    prepared, source_size, sent_size = prepare_visual_crop(photo_bytes, upscale)
    payload = cpu_crop_payload(field, model, prepared, anti_repeat=anti_repeat)
    output("=== OFFLINE CPU-ONLY SINGLE CNIC CROP ===")
    output("Field:", dict(FIELDS)[field])
    output(f"IMAGE_MODE: {upscale}x; source={source_size[0]}x{source_size[1]}; "
           f"sent={sent_size[0]}x{sent_size[1]}")
    if upscale == 2:
        output("LANCZOS UPSCALE: experimental, cannot recover missing characters.")
    output("LOCAL Ollama model:", model)
    output("One private crop stays on PC; inference only via 127.0.0.1:11434.")
    output("num_gpu=0 for this request; no OCR saves or production changes.")
    output("ANTI_REPEAT_MODE:", "EXPERIMENTAL" if anti_repeat else "OFF")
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
    if has_repetition_loop(text):
        output(
            f"SINGLE_CROP_UNRELIABLE: REPETITION_LOOP; "
            f"elapsed={elapsed:.2f}s; response_chars={len(text)}"
        )
        output("Repeated-word OCR rejected; no generated text printed or saved.")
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
    parser.add_argument("--upscale", type=int, choices=(1, 2), default=1,
                        help="Experimental in-memory 2x Lanczos enhancement; no files saved")
    parser.add_argument("--anti-repeat", action="store_true",
                        help="Experimental concise Urdu prompt and decoding penalty; never auto-correct")
    args = parser.parse_args()
    try:
        return 0 if run_single_cpu_crop(
            args.field, args.model, args.timeout, args.show_text,
            upscale=args.upscale, anti_repeat=args.anti_repeat,
        ) else 2
    except (OSError, ValueError, RuntimeError) as exc:
        print("SINGLE_CROP_FAILED: " + type(exc).__name__
              + " (private paths and text suppressed)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
