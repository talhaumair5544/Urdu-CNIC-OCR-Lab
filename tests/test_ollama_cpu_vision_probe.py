"""Safety and behavior tests for local-only Ollama CPU synthetic vision fallback."""
import io
import json
from unittest.mock import patch
from urllib.error import HTTPError
import unittest

from ollama_cpu_vision_probe import create_cpu_request, cpu_vision_test
from ollama_vision_runtime_probe import synthetic_test_image


class FakeResponse:
    def __init__(self, body):
        self.body=json.dumps(body).encode("utf-8")
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def read(self,n): return self.body[:n]


class FakeClient:
    def __init__(self, answers):
        self.answers=list(answers)
        self.requests=[]
    def open(self,req,timeout):
        self.requests.append((req.full_url, req.get_method(),
                              json.loads(req.data.decode()),timeout))
        answer=self.answers.pop(0)
        if isinstance(answer,Exception): raise answer
        return FakeResponse(answer)


def simulate(client,timeout=30):
    stream=[]
    with patch("ollama_cpu_vision_probe.local_request",
               return_value={"models":[{"model":"qwen3-vl:2b-instruct"}]}):
        ok=cpu_vision_test(
            "qwen3-vl:2b-instruct",timeout,client=client,
            output=lambda *a: stream.append(" ".join(map(str,a))),
        )
    return ok, "\n".join(stream)


class OllamaCpuVisionProbeTests(unittest.TestCase):
    def test_minimal_image_payload_forces_only_cpu_per_request(self):
        payload=create_cpu_request("qwen3-vl:2b-instruct",synthetic_test_image())
        self.assertEqual(payload["options"]["num_gpu"],0)
        self.assertFalse(payload["stream"])
        self.assertEqual(len(payload["messages"]),1)
        self.assertIn("images",payload["messages"][0])
        self.assertNotIn("think",payload)

    def test_cloud_model_rejected(self):
        with self.assertRaises(ValueError):
            create_cpu_request("qwen3-vl:235b-cloud",synthetic_test_image())

    def test_non_png_and_large_image_rejected(self):
        with self.assertRaises(ValueError):
            create_cpu_request("qwen3-vl:2b-instruct",b"not a PNG")
        with self.assertRaises(ValueError):
            create_cpu_request("qwen3-vl:2b-instruct",
                               synthetic_test_image()+b"x"*250001)

    def test_success_local_show_plus_synthetic_image(self):
        client=FakeClient([
            {"capabilities":["completion","vision"]},
            {"message":{"content":"TEST 123"},"done":True},
        ])
        success, output=simulate(client)
        self.assertTrue(success)
        self.assertIn("CPU_VISION_OK",output)
        self.assertIn("recognizable: YES",output)
        self.assertEqual(len(client.requests),2)
        self.assertEqual(client.requests[0][0],
                         "http://127.0.0.1:11434/api/show")
        self.assertEqual(client.requests[1][0],
                         "http://127.0.0.1:11434/api/chat")
        self.assertEqual(client.requests[1][2]["options"]["num_gpu"],0)
        self.assertNotIn("C:\\",output)

    def test_empty_or_wrong_synthetic_ocr_is_not_treated_as_success(self):
        client=FakeClient([
            {"capabilities":["completion","vision"]},
            {"message":{"content":"unrelated answer"}},
        ])
        success,output=simulate(client)
        self.assertFalse(success)
        self.assertIn("CPU_VISION_UNVERIFIED",output)
        self.assertIn("recognizable: NOT_CONFIRMED",output)

    def test_unsupported_model_capability_skips_image(self):
        client=FakeClient([{"capabilities":["completion"]}])
        success, output=simulate(client)
        self.assertFalse(success)
        self.assertIn("MODEL_NOT_VISION_CAPABLE",output)
        self.assertEqual(len(client.requests),1)

    def test_http_500_is_safely_classified_without_raw_text(self):
        private="C:\\SecretName\\sample_address.png"
        error=HTTPError(
            "http://127.0.0.1:11434/api/chat",500,
            "failure",{},
            io.BytesIO(json.dumps({
               "error":"prediction aborted, token repeat limit reached at "+private
            }).encode("utf-8"))
        )
        client=FakeClient([
            {"capabilities":["vision","completion"]},
            error,
        ])
        success,output=simulate(client)
        self.assertFalse(success)
        self.assertIn("HTTP=500",output)
        self.assertIn("PREDICTION",output.upper())
        self.assertNotIn(private,output)
        self.assertNotIn("SecretName",output)
        self.assertNotIn("token repeat limit reached",output)

    def test_missing_model_prevents_metadata_or_image_calls(self):
        client=FakeClient([])
        lines=[]
        with patch("ollama_cpu_vision_probe.local_request",
                   return_value={"models":[]}):
            result=cpu_vision_test("qwen3-vl:2b-instruct",30,client=client,
                     output=lambda *a: lines.append(" ".join(map(str,a))))
        self.assertFalse(result)
        self.assertEqual(client.requests,[])

    def test_timeout_validation(self):
        with self.assertRaises(ValueError):
            cpu_vision_test("qwen3-vl:2b-instruct",999)
        with self.assertRaises(ValueError):
            cpu_vision_test("qwen3-vl:2b-instruct",3)

    def test_bad_json_or_no_model_text_fail_closed(self):
        for bad_response in [{"message":{}},{"output":"not chat"}]:
            client=FakeClient([
                {"capabilities":["vision","completion"]},
                bad_response,
            ])
            status, output=simulate(client)
            self.assertFalse(status)
            self.assertIn("CPU_VISION_FAILED",output)

    def test_show_http_error_does_not_echo_private_server_path(self):
        error=HTTPError(
            "http://127.0.0.1:11434/api/show",500,"failed",{},
            io.BytesIO(b'{"error":"user_private_model_path"}')
        )
        client=FakeClient([error])
        success, output=simulate(client)
        self.assertFalse(success)
        self.assertIn("MODEL_SHOW_HTTP_ERROR",output)
        self.assertNotIn("user_private_model_path",output)

    def test_probe_source_does_not_open_original_cnic_photos(self):
        import inspect
        import ollama_cpu_vision_probe
        source=inspect.getsource(ollama_cpu_vision_probe)
        self.assertNotIn("front_precision",source)
        self.assertNotIn("six_box",source)
        self.assertNotIn("open(image_path",source)
        self.assertNotIn("read_bytes(",source)
        self.assertNotIn("ollama pull",source)

if __name__=="__main__":
    unittest.main()
