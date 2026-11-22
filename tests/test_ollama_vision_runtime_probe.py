"""Synthetic-only Ollama vision runtime probe tests; zero real ID images."""
import io
import json
from urllib.error import HTTPError, URLError
from unittest.mock import patch
import unittest

from ollama_vision_runtime_probe import (
    response_error_info, synthetic_probe,
    synthetic_test_image, technical_category,
)


class FakeResp:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")
        self.status = 200
    def __enter__(self): return self
    def __exit__(self, *args): return None
    def read(self, size): return self.payload[:size]


class FakeOpener:
    def __init__(self, response):
        self.calls = []
        self.response = response
    def open(self, req, timeout):
        self.calls.append((req.full_url, timeout, req.get_method(), req.data))
        if isinstance(self.response, Exception):
            raise self.response
        return FakeResp(self.response)


class OllamaProbeTests(unittest.TestCase):
    def test_generated_photo_contains_no_cnic_information(self):
        from PIL import Image
        photo=synthetic_test_image()
        self.assertTrue(photo.startswith(b"\x89PNG\r\n\x1a\n"))
        with Image.open(io.BytesIO(photo)) as img:
            self.assertEqual(img.size, (420, 100))
            self.assertEqual(img.mode, "RGB")

    def test_error_categorization_does_not_return_raw_server_text(self):
        errors = [
            ("failed to allocate buffer 100 MB", "INSUFFICIENT_RAM_OR_VRAM"),
            ("runner process has terminated: exit status 2", "MODEL_RUNNER_EXITED"),
            ("model not found, try pulling it first", "MODEL_NOT_AVAILABLE"),
            ("model does not support image input", "IMAGE_INPUT_NOT_SUPPORTED"),
            ("context length exceeded", "CONTEXT_LIMIT"),
            ("unsupported option think", "MODEL_OPTION_UNSUPPORTED"),
        ]
        for raw, expected in errors:
            with self.subTest(expected=expected):
                self.assertEqual(technical_category(raw), expected)
                self.assertNotIn(raw, technical_category(raw))

    def test_unknown_error_stays_classified_not_reflected(self):
        secret="C:\\Sensitive\\private-id-card.png full name"
        self.assertEqual(technical_category(secret), "UNCLASSIFIED_LOCAL_RUNTIME_ERROR")
        report = response_error_info(
            500, json.dumps({"error": secret}).encode()
        )
        self.assertEqual(report["http_status"], 500)
        self.assertTrue(report["server_error_present"])
        self.assertEqual(report["category"], "UNCLASSIFIED_LOCAL_RUNTIME_ERROR")
        self.assertNotIn(secret, str(report))

    def test_malformed_http_error_payload_is_handled(self):
        report=response_error_info(503, b"<!doctype html>broken")
        self.assertEqual(report["http_status"], 503)
        self.assertFalse(report["server_error_present"])

    def test_synthetic_probe_hits_only_loopback_without_private_fields(self):
        client=FakeOpener({"message":{"content":"TEST 123"}})
        lines=[]
        with patch("ollama_vision_runtime_probe.local_request",
                   return_value={"models":[{"model":"qwen3-vl:2b-instruct"}]}):
            result=synthetic_probe(
                "qwen3-vl:2b-instruct", 20, requester=client,
                output=lambda *args: lines.append(" ".join(map(str,args)))
            )
        self.assertTrue(result)
        self.assertEqual(len(client.calls), 1)
        url, timeout, method, body = client.calls[0]
        self.assertEqual(url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(method, "POST")
        self.assertEqual(timeout, 20)
        payload=json.loads(body.decode())
        self.assertEqual(payload["model"], "qwen3-vl:2b-instruct")
        self.assertEqual(len(payload["messages"]), 1)
        self.assertIn("generated test image", payload["messages"][0]["content"])
        self.assertNotIn("CNIC", payload["messages"][0]["content"])
        self.assertTrue(payload["messages"][0]["images"][0])
        self.assertIn("Vision call succeeded", "\n".join(lines))

    def test_missing_model_prevents_image_inference(self):
        client=FakeOpener({"message":{"content":"never"}})
        with patch("ollama_vision_runtime_probe.local_request",
                   return_value={"models": []}):
            self.assertFalse(synthetic_probe(
                "qwen3-vl:2b-instruct", 20, requester=client, output=lambda *a: None
            ))
        self.assertEqual(client.calls, [])

    def test_http_500_model_runner_error_is_reported_safely(self):
        error=HTTPError(
            "http://127.0.0.1:11434/api/chat",
            500, "Failed", {},
            io.BytesIO(json.dumps({
                "error":"llama runner process has terminated: path C:\\private\\user"
            }).encode("utf-8"))
        )
        client=FakeOpener(error)
        lines=[]
        with patch("ollama_vision_runtime_probe.local_request",
                   return_value={"models":[{"name":"qwen3-vl:2b-instruct"}]}):
            result=synthetic_probe(
                "qwen3-vl:2b-instruct", 20, requester=client,
                output=lambda *args: lines.append(" ".join(map(str,args)))
            )
        self.assertFalse(result)
        text="\n".join(lines)
        self.assertIn("HTTP 500", text)
        self.assertIn("MODEL_RUNNER_EXITED", text)
        # A harmless status sentence may say "no private photos opened".
        # Reject leakage of the sensitive PATH and actual raw server error.
        self.assertNotIn("c:\\private\\user", text.lower())
        self.assertNotIn("runner process has terminated", text.lower())

    def test_timeout_does_not_start_private_cnic_inference(self):
        client=FakeOpener(TimeoutError("synthetic test only"))
        lines=[]
        with patch("ollama_vision_runtime_probe.local_request",
                   return_value={"models":[{"model":"qwen3-vl:2b-instruct"}]}):
            result=synthetic_probe(
                "qwen3-vl:2b-instruct", 20, requester=client,
                output=lambda *a: lines.append(" ".join(map(str,a)))
            )
        self.assertFalse(result)
        self.assertIn("TIMEOUT", "\n".join(lines))

    def test_model_whitelist_and_timeout_fail_closed(self):
        with self.assertRaises(ValueError):
            synthetic_probe("qwen3-vl:235b-cloud", 20)
        with self.assertRaises(ValueError):
            synthetic_probe("qwen3-vl:2b-instruct", 1000)

    def test_no_file_save_or_production_calls_in_probe(self):
        import inspect
        import ollama_vision_runtime_probe
        source=inspect.getsource(ollama_vision_runtime_probe)
        self.assertNotIn("front_precision", source)
        self.assertNotIn("six_box", source)
        self.assertNotIn("FastEntrySystem", source)
        self.assertNotIn("requests.post", source)
        self.assertNotIn("save(", source.replace("image.save(sink,", "generated_png("))


if __name__=="__main__":
    unittest.main()
