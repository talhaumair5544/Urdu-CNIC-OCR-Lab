#!/usr/bin/env python3
"""SAFE Ollama vision runtime probe using ONLY an artificial test picture.

Checks the already installed local vision model with one synthetic image
saying 'TEST 123'. No CNIC photo, identity, saved crop, address or personal
file is opened. Only http://127.0.0.1:11434 is contacted; proxy disabled.
Categorizes HTTP failures locally without printing raw server response,
which might otherwise contain sensitive local paths or model prompts.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import socket
import sys
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from ollama_vision_cnic_offline import (
    HOST, ALLOWED_MODELS, installed_models, local_request, make_chat_payload,
)


def synthetic_test_image() -> bytes:
    """Make a generated black-on-white textline in memory, never persisted."""
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (420, 100), "white")
    pen = ImageDraw.Draw(image)
    pen.rectangle((8, 8, 410, 90), outline="black", width=2)
    pen.text((48, 34), "TEST 123", fill="black", stroke_width=1)
    sink = io.BytesIO()
    image.save(sink, format="PNG")
    return sink.getvalue()


def technical_category(message: str) -> str:
    """Whitelist classification ONLY; never show arbitrary Ollama error text."""
    text = message.lower()
    if any(word in text for word in (
        "out of memory", "not enough memory", "insufficient memory",
        "could not allocate", "failed to allocate", "memory allocation",
        "no available memory", "requires more system memory",
    )):
        return "INSUFFICIENT_RAM_OR_VRAM"
    if any(word in text for word in (
        "runner process has terminated", "runner has unexpectedly stopped",
        "llama runner process", "runner exited", "model runner crashed",
        "llama runner terminated",
    )):
        return "MODEL_RUNNER_EXITED"
    if "does not support image" in text or "not a vision model" in text:
        return "IMAGE_INPUT_NOT_SUPPORTED"
    if any(word in text for word in (
        "model not found", "try pulling it first", "model manifest missing",
    )):
        return "MODEL_NOT_AVAILABLE"
    if "context length" in text or "exceed" in text and "context" in text:
        return "CONTEXT_LIMIT"
    if "invalid option" in text or "unsupported option" in text:
        return "MODEL_OPTION_UNSUPPORTED"
    return "UNCLASSIFIED_LOCAL_RUNTIME_ERROR"


def response_error_info(status: int, payload: bytes) -> dict:
    """Read only local server's bounded error; output category not content."""
    try:
        result = json.loads(payload.decode("utf-8", errors="replace"))
    except (ValueError, UnicodeError):
        result = {}
    error = result.get("error") if isinstance(result, dict) else ""
    if not isinstance(error, str):
        error = ""
    return {
        "http_status": status,
        "category": technical_category(error),
        "server_error_present": bool(error),
    }


def synthetic_probe(model: str, timeout: int = 60, *, requester=None,
                    output=print) -> bool:
    """Run just ONE image+text request, fail closed on errors/timeouts."""
    if model not in ALLOWED_MODELS:
        raise ValueError("Only allowlisted local Ollama vision models")
    if not 5 <= timeout <= 180:
        raise ValueError("timeout must be 5..180 seconds")
    tags = installed_models(local_request("/api/tags", timeout=5,
                                         opener=requester))
    if model not in tags:
        output("MODEL_MISSING: Public model must be installed locally first.")
        return False
    image = synthetic_test_image()
    req_data = make_chat_payload(
        "name", model=model, image_bytes=image,
        num_predict=32,
    )
    # This is an artificial TEST image; no private data in prompt/payload.
    req_data["messages"][0]["content"] = (
        "Read the text from this simple generated test image only. "
        "It is NOT a real ID card or personal photo. Reply with just the text."
    )
    req_data["keep_alive"] = "1m"
    req = Request(
        HOST + "/api/chat",
        data=json.dumps(req_data).encode("utf-8"),
        method="POST", headers={"Content-Type": "application/json"},
    )
    client = requester or build_opener(ProxyHandler({}))
    output("SYNTHETIC VISION CHECK: local model=" + model)
    output("Generated image contains only TEST 123. No private photos opened.")
    output("HTTP target=127.0.0.1:11434; proxy disabled; one request only.")
    started = perf_counter()
    try:
        with client.open(req, timeout=timeout) as resp:
            raw = resp.read(1_000_000)
            status = getattr(resp, "status", 200)
    except HTTPError as error:
        detail = response_error_info(
            int(error.code), error.read(4096)
        )
        output(f"PROBE FAILED: HTTP {detail['http_status']} "
               f"| category={detail['category']} "
               f"| had_diagnostic={detail['server_error_present']}")
        return False
    except (TimeoutError, socket.timeout):
        output(f"PROBE FAILED: TIMEOUT after {timeout}s. "
               "Model startup/inference may exceed this limit.")
        return False
    except URLError as error:
        reason = error.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            output(f"PROBE FAILED: TIMEOUT after {timeout}s.")
        else:
            output("PROBE FAILED: LOCAL_OLLAMA_TRANSPORT_ERROR.")
        return False
    except (ConnectionError, OSError):
        output("PROBE FAILED: LOCAL_OLLAMA_CONNECTION_ERROR.")
        return False
    elapsed = perf_counter()-started
    try:
        message = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError):
        output(f"PROBE FAILED: INVALID_LOCAL_RESPONSE | HTTP {status}.")
        return False
    if not isinstance(message, dict):
        output("PROBE FAILED: BAD_LOCAL_JSON_SHAPE.")
        return False
    if isinstance(message.get("error"), str) and message["error"]:
        output("PROBE FAILED: " + technical_category(message["error"]))
        return False
    chat = message.get("message")
    if not isinstance(chat, dict) or not isinstance(chat.get("content"), str):
        output("PROBE FAILED: NO_MODEL_TEXT_RESPONSE.")
        return False
    content = chat["content"].strip()
    output(f"PROBE FINISHED: local HTTP={status}; wall_time={elapsed:.1f}s; "
           f"response_chars={len(content)}.")
    # Test transcription is not used to claim real Urdu/CNIC accuracy.
    output("TEST-TEXT READABILITY:", "CONTAINS_EXPECTED_TEST"
           if "test" in content.lower() else "NO_EXACT_TEST_MATCH")
    output("Vision call succeeded; private OCR quality STILL UNTESTED.")
    return True


def main() -> int:
    p = argparse.ArgumentParser(
        description="Offline synthetic Ollama image-model test; reads zero private images"
    )
    p.add_argument("--model", choices=ALLOWED_MODELS,
                   default="qwen3-vl:2b-instruct")
    p.add_argument("--timeout", type=int, default=60)
    a = p.parse_args()
    try:
        return 0 if synthetic_probe(a.model, a.timeout) else 2
    except Exception as exc:
        print("PROBE FAILED: " + type(exc).__name__ +
              " (details suppressed to protect private local data)",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
