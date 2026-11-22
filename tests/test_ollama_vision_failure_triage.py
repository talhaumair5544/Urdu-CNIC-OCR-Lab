"""No private images: staged Ollama synthetic failure triage tests."""
import io
import json
from urllib.error import HTTPError
from unittest.mock import patch
import unittest

from ollama_vision_failure_triage import (
    decode_error_data, do_local_call, probe_payload,
    safe_error_facts, triage,
)


class MockResponse:
    status = 200
    def __init__(self, object_data):
        self.payload=json.dumps(object_data).encode()
    def __enter__(self): return self
    def __exit__(self,*unused): return None
    def read(self, n): return self.payload[:n]


class MockOpener:
    def __init__(self, response):
        self.responses=list(response)
        self.requests=[]
    def open(self, req, timeout):
        self.requests.append((req.full_url, req.get_method(),
                              json.loads(req.data.decode()), timeout))
        result=self.responses.pop(0)
        if isinstance(result, Exception): raise result
        return MockResponse(result)


def error_response(text):
    return HTTPError(
        "http://127.0.0.1:11434/api/chat", 500,
        "Model failure", {},
        io.BytesIO(json.dumps({"error":text}).encode("utf-8"))
    )


class OllamaTriageSyntheticTests(unittest.TestCase):
    def test_all_request_modes_are_local(self):
        for mode in ("text-minimal", "image-minimal", "image-original-options"):
            with self.subTest(mode=mode):
                body=probe_payload("qwen3-vl:2b-instruct", mode)
                self.assertEqual(body["model"], "qwen3-vl:2b-instruct")
                self.assertEqual(body["stream"], False)
                self.assertEqual(len(body["messages"]), 1)
                if mode == "text-minimal":
                    self.assertNotIn("images", body["messages"][0])
                    self.assertNotIn("think", body)
                elif mode == "image-minimal":
                    self.assertIn("images", body["messages"][0])
                    self.assertNotIn("options", body)
                    self.assertNotIn("think", body)
                else:
                    self.assertIn("images", body["messages"][0])
                    self.assertIn("think", body)
                    self.assertIn("options", body)

    def test_fake_nonvision_cloud_models_rejected(self):
        with self.assertRaises(ValueError):
            probe_payload("qwen3-vl:235b-cloud", "image-minimal")
        with self.assertRaises(ValueError):
            probe_payload("qwen3-vl:2b-instruct", "unknown")

    def test_http_server_error_is_whitelisted_and_path_never_returned(self):
        secret="C:\\Users\\SomePerson\\private-id.png"
        raw="llama-server reported out-of-memory during startup: "+secret
        facts=safe_error_facts(500, raw)
        self.assertEqual(facts["http_status"], 500)
        self.assertIn("MEMORY_ALLOCATION", facts["signals"])
        self.assertEqual(len(facts["diagnostic_fingerprint"]), 12)
        self.assertNotIn(secret, str(facts))
        self.assertNotIn("SomePerson", str(facts))

    def test_existing_out_of_memory_classification_not_overwritten(self):
        result=safe_error_facts(500, "failed to allocate buffer 200 MB")
        self.assertEqual(result["category"], "INSUFFICIENT_RAM_OR_VRAM")
        self.assertIn("MEMORY_ALLOCATION", result["signals"])

    def test_newer_ollama_hyphenated_out_of_memory_classification(self):
        facts=safe_error_facts(
            500, "llama-server reported out-of-memory during startup"
        )
        self.assertEqual(facts["category"], "INSUFFICIENT_RAM_OR_VRAM")
        self.assertIn("MEMORY_ALLOCATION", facts["signals"])

    def test_unknown_error_still_returns_fingerprint_only(self):
        secret="private account and confidential image contents"
        result=decode_error_data(json.dumps({"error":secret}).encode(),500)
        self.assertEqual(result["category"], "UNCLASSIFIED_LOCAL_RUNTIME_ERROR")
        self.assertEqual(result["signals"], [])
        self.assertNotIn(secret, str(result))

    def test_text_only_failure_stops_before_image_probe(self):
        client=MockOpener([error_response("unable to load model: bad tensor")])
        output=[]
        with patch("ollama_vision_failure_triage.local_request",
                   return_value={"models":[{"model":"qwen3-vl:2b-instruct"}]}):
            result=triage("qwen3-vl:2b-instruct",20,
                          output=lambda *a: output.append(" ".join(map(str,a))),
                          client=client)
        self.assertFalse(result)
        self.assertEqual(len(client.requests),1)
        self.assertNotIn("images", client.requests[0][2]["messages"][0])
        self.assertIn("Model cannot complete even a text-only request",
                      "\n".join(output))
        self.assertNotIn("bad tensor", "\n".join(output))

    def test_only_second_image_request_failed_is_vision_specific(self):
        client=MockOpener([
            {"message":{"content":"OK"}},
            error_response("unsupported vision encoder"),
        ])
        output=[]
        with patch("ollama_vision_failure_triage.local_request",
                   return_value={"models":[{"model":"qwen3-vl:2b-instruct"}]}):
            self.assertFalse(triage("qwen3-vl:2b-instruct",20,
                       output=lambda *a: output.append(" ".join(map(str,a))),
                       client=client))
        self.assertEqual(len(client.requests),2)
        self.assertIn("minimal synthetic image failed", "\n".join(output))

    def test_original_options_failure_identifies_options_path(self):
        client=MockOpener([
            {"message":{"content":"OK"}},
            {"message":{"content":"TEST 123"}},
            error_response("unsupported option think"),
        ])
        output=[]
        with patch("ollama_vision_failure_triage.local_request",
                   return_value={"models":[{"model":"qwen3-vl:2b-instruct"}]}):
            self.assertFalse(triage("qwen3-vl:2b-instruct",20,
                      output=lambda *a: output.append(" ".join(map(str,a))),
                      client=client))
        self.assertEqual(len(client.requests),3)
        self.assertIn("options failed", "\n".join(output))
        self.assertIn("MODEL_OPTION_UNSUPPORTED", "\n".join(output))

    def test_all_synthetic_modes_can_succeed_without_private_images(self):
        client=MockOpener([{"message":{"content":"OK"}},
                           {"message":{"content":"TEST"}},
                           {"message":{"content":"TEST"}}])
        output=[]
        with patch("ollama_vision_failure_triage.local_request",
                   return_value={"models":[{"model":"qwen3-vl:2b-instruct"}]}):
            self.assertTrue(triage("qwen3-vl:2b-instruct",20,
                     output=lambda *a: output.append(" ".join(map(str,a))),
                     client=client))
        self.assertEqual(len(client.requests),3)
        self.assertIn("ALL SYNTHETIC MODES WORK", "\n".join(output))
        for url, method, payload, _ in client.requests:
            self.assertEqual(url,"http://127.0.0.1:11434/api/chat")
            self.assertEqual(method,"POST")
            self.assertNotIn("CNIC",str(payload))

    def test_timeout_is_rejected_before_model_loaded(self):
        client=MockOpener([])
        with self.assertRaises(ValueError):
            do_local_call("qwen3-vl:2b-instruct","text-minimal",999,client=client)
        self.assertEqual(client.requests,[])

    def test_missing_model_has_no_image_inference(self):
        client=MockOpener([])
        with patch("ollama_vision_failure_triage.local_request",
                   return_value={"models":[]}):
            self.assertFalse(triage("qwen3-vl:2b-instruct",20,
                                   output=lambda *a: None,client=client))
        self.assertEqual(client.requests,[])


if __name__=="__main__":
    unittest.main()
