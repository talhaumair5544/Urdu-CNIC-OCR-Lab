#!/usr/bin/env python3
"""One controlled CPU-only Qwen3-VL vision test against LOCAL Ollama.

Runs exactly one generated synthetic TEST 123 image in RAM, NEVER
reads Pakistani CNIC/name/address crops. Local HTTP only, no proxies.
Set num_gpu=0 ONLY for this request (not an Ollama global setting).
Prints model capability, runtime, HTTP status and sanitized diagnostic
clues. No downloads, files, restarts, copies or model deletion.
"""
from __future__ import annotations

import argparse
import base64
import json
import socket
import sys
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from ollama_vision_cnic_offline import ALLOWED_MODELS, HOST, installed_models, local_request
from ollama_vision_runtime_probe import synthetic_test_image
from ollama_vision_failure_triage import decode_error_data


def create_cpu_request(model: str, synthetic_png: bytes) -> dict:
    if model not in ALLOWED_MODELS:
        raise ValueError("Cloud/unapproved model forbidden")
    if not synthetic_png.startswith(b"\x89PNG\r\n\x1a\n") or len(synthetic_png) > 250_000:
        raise ValueError("Only generated small PNG test images accepted")
    return {
        "model": model,
        "messages": [{
            "role": "user",
            "content": "Read ONLY the text printed in this synthetic TEST image. Reply only with the text.",
            "images": [base64.b64encode(synthetic_png).decode("ascii")],
        }],
        "stream": False,
        "keep_alive": "1m",
        "options": {"num_gpu": 0, "num_predict": 32, "temperature": 0},
    }


def cpu_vision_test(model: str, timeout: int, *, client=None, output=print) -> bool:
    if model not in ALLOWED_MODELS or not 10 <= timeout <= 240:
        raise ValueError("Model or timeout rejected")
    requester = client or build_opener(ProxyHandler({}))
    installed = installed_models(local_request(
        "/api/tags", timeout=5, opener=requester,
    ))
    if model not in installed:
        output("MODEL_NOT_INSTALLED; no image inference attempted.")
        return False

    # Official local /api/show contains capability list. Do not print
    # modelfile, template or model_info; those may contain local paths.
    show_payload = json.dumps({"model": model}).encode("utf-8")
    show_req = Request(
        HOST + "/api/show", data=show_payload,
        method="POST", headers={"Content-Type": "application/json"},
    )
    output("=== LOCAL QWEN VISION CPU-ONLY CONTROLLED PROBE ===")
    output("NO PRIVATE CNIC, names, images or Urdu addresses read.")
    output("One request to loopback with options.num_gpu=0; proxy disabled.")
    try:
        with requester.open(show_req, timeout=8) as response:
            info = json.loads(response.read(100000).decode("utf-8"))
        caps = info.get("capabilities", []) if isinstance(info, dict) else []
        caps = caps if isinstance(caps, list) else []
        output("Local model reports vision capability:", "vision" in caps)
        if "vision" not in caps:
            output("MODEL_NOT_VISION_CAPABLE: not proceeding with image request.")
            return False
    except HTTPError as exc:
        report = decode_error_data(exc.read(8192), exc.code)
        output(f"MODEL_SHOW_HTTP_ERROR: {report['http_status']} "
               f"category={report['category']}")
        return False
    except (URLError, OSError, ValueError, TypeError):
        output("MODEL_SHOW_FAILED: local metadata endpoint unavailable.")
        return False

    request = Request(
        HOST + "/api/chat",
        data=json.dumps(create_cpu_request(model, synthetic_test_image())).encode("utf-8"),
        method="POST", headers={"Content-Type": "application/json"},
    )
    started = perf_counter()
    try:
        with requester.open(request, timeout=timeout) as response:
            answer = json.loads(response.read(100000).decode("utf-8"))
    except HTTPError as exc:
        report = decode_error_data(exc.read(8192), exc.code)
        output(
            f"CPU_VISION_FAILED: HTTP={report['http_status']} "
            f"category={report['category']} "
            f"clues={','.join(report['signals']) or 'NONE'} "
            f"fingerprint={report['diagnostic_fingerprint']}"
        )
        return False
    except (socket.timeout, TimeoutError):
        output(f"CPU_VISION_FAILED: TIMEOUT after {timeout}s")
        return False
    except (URLError, OSError, ValueError, TypeError):
        output("CPU_VISION_FAILED: LOCAL_API_OR_RESPONSE_ERROR")
        return False

    if not isinstance(answer, dict):
        output("CPU_VISION_FAILED: MALFORMED_RESPONSE")
        return False
    if isinstance(answer.get("error"), str) and answer["error"]:
        from ollama_vision_failure_triage import safe_error_facts
        report = safe_error_facts(200, answer["error"])
        output(
            f"CPU_VISION_FAILED: MODEL_RESPONSE_ERROR "
            f"category={report['category']} "
            f"clues={','.join(report['signals']) or 'NONE'} "
            f"fingerprint={report['diagnostic_fingerprint']}"
        )
        return False
    message = answer.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        output("CPU_VISION_FAILED: EMPTY_OR_BAD_MODEL_TEXT")
        return False
    raw = message["content"].strip()
    seconds = round(perf_counter() - started, 2)
    output(f"CPU_VISION_OK: elapsed={seconds}s; "
           f"response_chars={len(raw)}; 15s_target={'MET' if seconds <= 15 else 'EXCEEDED'}")
    recognized = "TEST" in raw.upper()
    output("Artificial TEST transcription recognizable:",
           "YES" if recognized else "NOT_CONFIRMED")
    output("No original CNIC character, number or address verified.")
    if not recognized:
        output("CPU_VISION_UNVERIFIED: image transcription did not match synthetic text.")
    return recognized


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local CPU-only Qwen3-VL vision probe using synthetic TEST PNG"
    )
    parser.add_argument("--model", choices=ALLOWED_MODELS, default="qwen3-vl:2b-instruct")
    parser.add_argument("--timeout", type=int, default=150)
    args = parser.parse_args()
    try:
        return 0 if cpu_vision_test(args.model, args.timeout) else 2
    except Exception as exc:
        print("SAFE CPU PROBE ERROR: " + type(exc).__name__
              + " (private server error details suppressed)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
