#!/usr/bin/env python3
"""Diagnose local Ollama Qwen3-VL HTTP 500 with synthetic-only requests.

Three progressive checks can isolate:
  1) model loading / text generation (no image)
  2) image processing with minimal supported /api/chat payload
  3) image processing with the OCR Lab's original options
All requests use generated TEST 123 image at most, never any private photo.
Errors yield only whitelisted technical clues and SHA256 fingerprints,
NEVER raw server error strings, private prompts, paths or stack traces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from ollama_vision_cnic_offline import (
    ALLOWED_MODELS, HOST, installed_models, local_request, make_chat_payload,
)
from ollama_vision_runtime_probe import (
    synthetic_test_image, technical_category,
)

ERROR_CLUES = {
    "MEMORY_ALLOCATION": ("memory", "out of memory", "allocation", "allocate", "oom"),
    "MODEL_LOAD": ("load model", "loading model", "unable to load", "failed to load"),
    "RUNNER_CRASH": ("runner", "exited", "terminated", "crash", "llama-server"),
    "VISION_ENCODER": ("vision encoder", "image encoder", "vision projector", "mmproj", "projector", "encoder"),
    "MODEL_FORMAT": ("gguf", "architecture", "tensor", "unsupported model"),
    "REQUEST_OPTION": ("think", "option", "parameter", "context length", "num_ctx"),
    "GPU_BACKEND": ("cuda", "vulkan", "rocm", "gpu", "device", "driver"),
    "FILE_OR_PERMISSION": ("permission", "access denied", "file not found"),
    "TIMEOUT": ("timeout", "timed out"),
    "PREDICTION_ABORTED": ("prediction aborted", "token repeat limit reached", "token repetition limit"),
}


def safe_error_facts(http_status: int, error_text: str) -> dict:
    """Never include the arbitrary server error text in returned facts."""
    lowered = error_text.lower()
    category = technical_category(error_text)
    # Newer Ollama versions may hyphenate out-of-memory and phrase
    # model-loading failures differently from the older recognizer.
    if "out-of-memory" in lowered or "insufficient system memory" in lowered:
        category = "INSUFFICIENT_RAM_OR_VRAM"
    elif category == "UNCLASSIFIED_LOCAL_RUNTIME_ERROR":
        if any(token in lowered for token in (
            "unable to load model", "failed to load model",
            "error loading model", "failed to initialize model",
        )):
            category = "MODEL_LOAD_FAILURE"
        elif "vision encoder" in lowered or "image encoder" in lowered:
            category = "VISION_ENCODER_ERROR"
    return {
        "http_status": int(http_status),
        "category": category,
        "signals": [name for name, keywords in ERROR_CLUES.items()
                    if any(keyword in lowered for keyword in keywords)],
        "diagnostic_fingerprint": (
            hashlib.sha256(error_text.encode("utf-8")).hexdigest()[:12]
            if error_text else "none"
        ),
        "had_server_message": bool(error_text),
    }


def decode_error_data(blob: bytes, status: int) -> dict:
    """Bounded local HTTP body; no reflected text or JSON keys in output."""
    try:
        parsed = json.loads(blob[:8192].decode("utf-8", errors="replace"))
        value = parsed.get("error", "") if isinstance(parsed, dict) else ""
    except ValueError:
        value = ""
    return safe_error_facts(status, value if isinstance(value, str) else "")


def probe_payload(model: str, mode: str) -> dict:
    if model not in ALLOWED_MODELS:
        raise ValueError("Only approved local vision model allowed")
    if mode == "text-minimal":
        return {
            "model": model, "stream": False, "keep_alive": "1m",
            "messages": [{"role": "user", "content": "Reply exactly OK."}],
        }
    if mode == "image-minimal":
        import base64
        return {
            "model": model, "stream": False, "keep_alive": "1m",
            "messages": [{
                "role": "user",
                "content": "Read only the text on this generated test image.",
                "images": [base64.b64encode(synthetic_test_image()).decode("ascii")],
            }],
        }
    if mode == "image-original-options":
        payload = make_chat_payload(
            "name", model=model, image_bytes=synthetic_test_image(),
            num_predict=32,
        )
        payload["messages"][0]["content"] = (
            "Read only the text on this generated TEST 123 image."
        )
        payload["keep_alive"] = "1m"
        return payload
    raise ValueError("Unknown synthetic probe mode")


def do_local_call(model: str, mode: str, timeout: int, *, client=None) -> dict:
    if not 5 <= timeout <= 180:
        raise ValueError("timeout must be 5..180 seconds")
    data = json.dumps(probe_payload(model, mode)).encode("utf-8")
    req = Request(
        HOST + "/api/chat", data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    requester = client or build_opener(ProxyHandler({}))
    started = perf_counter()
    try:
        with requester.open(req, timeout=timeout) as response:
            payload = response.read(1048576)
            status = getattr(response, "status", 200)
    except HTTPError as exc:
        facts = decode_error_data(exc.read(8192), exc.code)
        return {"success": False, "kind": "HTTP_ERROR",
                "elapsed": round(perf_counter()-started, 2), **facts}
    except (TimeoutError, socket.timeout):
        return {"success": False, "kind": "TIMEOUT",
                "elapsed": round(perf_counter()-started, 2)}
    except URLError as exc:
        kind = (
            "TIMEOUT"
            if isinstance(exc.reason, (TimeoutError, socket.timeout))
            else "LOCAL_TRANSPORT_ERROR"
        )
        return {"success": False, "kind": kind,
                "elapsed": round(perf_counter()-started, 2)}
    except OSError:
        return {"success": False, "kind": "LOCAL_CONNECTION_ERROR",
                "elapsed": round(perf_counter()-started, 2)}
    try:
        response = json.loads(payload.decode("utf-8"))
    except (UnicodeError, ValueError):
        return {"success": False, "kind": "BAD_JSON",
                "elapsed": round(perf_counter()-started, 2)}
    if not isinstance(response, dict):
        return {"success": False, "kind": "BAD_JSON_SHAPE",
                "elapsed": round(perf_counter()-started, 2)}
    if isinstance(response.get("error"), str) and response["error"]:
        return {"success": False, "kind": "LOCAL_MODEL_ERROR",
                "elapsed": round(perf_counter()-started, 2),
                **safe_error_facts(status, response["error"])}
    message = response.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        return {"success": False, "kind": "NO_TEXT_RESPONSE",
                "elapsed": round(perf_counter()-started, 2)}
    return {
        "success": True, "kind": "OK",
        "elapsed": round(perf_counter()-started, 2),
        "response_characters": len(message["content"]),
    }


def triage(model: str, timeout: int, output=print, *, client=None) -> bool:
    if model not in ALLOWED_MODELS:
        raise ValueError("Cloud/non-vision model prohibited")
    local = installed_models(
        local_request("/api/tags", timeout=5, opener=client)
    )
    if model not in local:
        output("MODEL_NOT_INSTALLED: use the existing registered Ollama launcher.")
        return False
    output("=== QWEN3-VL HTTP 500 ROOT-CAUSE TRIAGE (SYNTHETIC ONLY) ===")
    output("No private image, CNIC, name, address or OCR crop opened.")
    output("Only 127.0.0.1:11434; proxies disabled; zero downloads.")
    for mode in ("text-minimal", "image-minimal", "image-original-options"):
        output("START:", mode)
        result = do_local_call(model, mode, timeout, client=client)
        if result["success"]:
            output(
                f"  SUCCESS: {result['elapsed']}s; "
                f"response_chars={result['response_characters']}"
            )
            continue
        output(f"  FAILED: kind={result['kind']}; "
               f"elapsed={result['elapsed']}s"
               + (f"; HTTP={result['http_status']}; "
                  f"class={result['category']}; "
                  f"clues={','.join(result['signals']) or 'NONE'}; "
                  f"fingerprint={result['diagnostic_fingerprint']}"
                  if "http_status" in result else ""))
        if mode == "text-minimal":
            output("DIAGNOSIS: Model cannot complete even a text-only request. "
                   "Investigate model runner, memory, Ollama server logs.")
        elif mode == "image-minimal":
            output("DIAGNOSIS: text-only worked, minimal synthetic image failed even "
                   "without OCR Lab options. Investigate vision runner/encoder.")
        else:
            output("DIAGNOSIS: minimal synthetic image worked, but OCR Lab "
                   "options failed. Investigate optional think/num_ctx/options.")
        output("STOPPED: do NOT retry seven private CNIC fields.")
        return False
    output("ALL SYNTHETIC MODES WORK. Original HTTP 500 may be linked to "
           "specific private image dimensions/format or transient daemon state.")
    output("NO REAL-ID ACCURACY VERIFIED. Only then retry a single private field.")
    return True


def main() -> int:
    p = argparse.ArgumentParser(
        description="Synthetic-only, privacy-safe Ollama vision HTTP 500 triage"
    )
    p.add_argument("--model", choices=ALLOWED_MODELS,
                   default="qwen3-vl:2b-instruct")
    p.add_argument("--timeout", type=int, default=60)
    args = p.parse_args()
    try:
        return 0 if triage(args.model, args.timeout) else 2
    except Exception as exc:
        print("TRIAGE ERROR: " + type(exc).__name__
              + " (raw local diagnostic suppressed)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
