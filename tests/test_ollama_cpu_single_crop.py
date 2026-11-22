"""No real ID photos: CPU-only single validated crop OCR unit tests."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
import unittest

from PIL import Image

from ollama_cpu_single_crop import cpu_crop_payload, run_single_cpu_crop, prepare_visual_crop, has_repetition_loop


def fake_png_bytes() -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (220, 70), "white").save(stream, format="PNG")
    return stream.getvalue()


class FakeResponse:
    def __init__(self, payload):
        self.data = json.dumps(payload).encode("utf-8")
    def __enter__(self): return self
    def __exit__(self, *args): return None
    def read(self, size): return self.data[:size]


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
    def open(self, request, timeout):
        self.requests.append((
            request.full_url, request.get_method(),
            json.loads(request.data.decode("utf-8")), timeout,
        ))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return FakeResponse(response)


def simulate(field: str, reply: dict | Exception, *,
             show_text: bool = False, installed: bool = True):
    with TemporaryDirectory() as temp:
        filename = Path(temp)/"selected.png"
        filename.write_bytes(fake_png_bytes())
        client = FakeClient([reply])
        result_lines = []
        with patch("ollama_cpu_single_crop.local_request", return_value={
            "models": [{"model": "qwen3-vl:2b-instruct"}] if installed else [],
        }):
            good = run_single_cpu_crop(
                field=field, model="qwen3-vl:2b-instruct",
                opener=client, selected_paths={field: filename},
                show_text=show_text, timeout_seconds=60,
                output=lambda *args: result_lines.append(" ".join(map(str, args))),
            )
        return good, "\n".join(result_lines), client.requests


class CpuSingleCropSyntheticTests(unittest.TestCase):
    def test_cpu_options_minimal_and_no_think_or_ctx(self):
        payload = cpu_crop_payload("name", "qwen3-vl:2b-instruct", fake_png_bytes())
        self.assertEqual(payload["options"]["num_gpu"], 0)
        self.assertNotIn("think", payload)
        self.assertNotIn("num_ctx", payload["options"])
        self.assertNotIn("top_k", payload["options"])
        self.assertEqual(len(payload["messages"][0]["images"]), 1)

    def test_urdu_options_and_prompt(self):
        payload = cpu_crop_payload("current_2", "qwen3-vl:2b-instruct", fake_png_bytes())
        self.assertEqual(payload["options"]["num_gpu"], 0)
        self.assertEqual(payload["options"]["num_predict"], 160)
        self.assertIn("اردو", payload["messages"][0]["content"])
        self.assertNotIn("current_1", str(payload))

    def test_invalid_model_and_bad_image_rejected(self):
        with self.assertRaises(ValueError):
            cpu_crop_payload("name", "qwen3-vl:235b-cloud", fake_png_bytes())
        with self.assertRaises(ValueError):
            cpu_crop_payload("wrong_field", "qwen3-vl:2b-instruct", fake_png_bytes())
        with self.assertRaises(ValueError):
            cpu_crop_payload("name", "qwen3-vl:2b-instruct", b"bad image")

    def test_single_success_exactly_one_local_request(self):
        ok, output, requests = simulate("name", {
            "message": {"role": "assistant", "content": "EXAMPLE NAME"},
            "total_duration": 3_000_000_000,
        })
        self.assertTrue(ok)
        self.assertEqual(len(requests), 1)
        url, method, payload, timeout = requests[0]
        self.assertEqual(url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(method, "POST")
        self.assertEqual(timeout, 60)
        self.assertEqual(payload["options"]["num_gpu"], 0)
        self.assertIn("SINGLE_CROP_OK", output)
        self.assertIn("PRIVATE OCR HIDDEN", output)
        self.assertNotIn("EXAMPLE NAME", output)

    def test_show_text_is_opt_in_only(self):
        ok, output, requests = simulate(
            "name", {"message": {"content": "EXAMPLE NAME"}},
            show_text=True,
        )
        self.assertTrue(ok)
        self.assertIn("OCR: EXAMPLE NAME", output)

    def test_identity_digits_never_printed_even_with_show_text(self):
        fake_id = "12345-1234567-1"
        ok, output, requests = simulate(
            "cnic", {"message": {"content": fake_id}},
            show_text=True,
        )
        self.assertTrue(ok)
        self.assertNotIn(fake_id, output)
        self.assertIn("XXXXX-XXXXXXX-X", output)

    def test_urdu_back_field_remains_separate(self):
        ok, output, requests = simulate(
            "permanent_2", {"message": {"content": "مثالی گاؤں"}},
        )
        self.assertTrue(ok)
        self.assertIn("Urdu script detected: True", output)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][2]["options"]["num_gpu"], 0)
        self.assertNotIn("مثالی گاؤں", output)

    def test_http_500_error_never_leaks_private_server_details(self):
        fake_private = "C:\\SensitivePath\\secret_id_file.png"
        response = HTTPError(
            "http://127.0.0.1:11434/api/chat",
            500, "error", {},
            io.BytesIO(json.dumps({
                "error": "out of memory while loading " + fake_private,
            }).encode("utf-8")),
        )
        ok, output, requests = simulate("name", response)
        self.assertFalse(ok)
        self.assertIn("SINGLE_CROP_FAILED: HTTP=500", output)
        self.assertIn("INSUFFICIENT_RAM_OR_VRAM", output)
        self.assertNotIn("SensitivePath", output)
        self.assertNotIn("secret_id_file.png", output)

    def test_missing_model_means_no_private_inference(self):
        ok, output, requests = simulate(
            "name", {"message":{"content":"unused"}}, installed=False,
        )
        self.assertFalse(ok)
        self.assertEqual(requests, [])
        self.assertIn("MODEL NOT INSTALLED", output)

    def test_empty_model_text_is_not_counted_as_success(self):
        ok, output, requests = simulate("name", {
            "message": {"content": ""},
        })
        self.assertFalse(ok)
        self.assertIn("SINGLE_CROP_EMPTY", output)
        self.assertIn("response_chars=0", output)

    def test_timeout_limit_rejected(self):
        with self.assertRaises(ValueError):
            run_single_cpu_crop("name", "qwen3-vl:2b-instruct", timeout_seconds=999)
        with self.assertRaises(ValueError):
            run_single_cpu_crop("name", "qwen3-vl:2b-instruct", timeout_seconds=1)

    def test_real_crop_session_path_selection_is_role_scoped(self):
        with TemporaryDirectory() as temp:
            name = Path(temp)/"name.png"
            name.write_bytes(fake_png_bytes())
            father = Path(temp)/"father.png"
            father.write_bytes(b"DO NOT READ")
            client = FakeClient([{"message": {"content": "EXAMPLE NAME"}}])
            lines = []
            with patch("ollama_cpu_single_crop.local_request", return_value={
                "models":[{"model":"qwen3-vl:2b-instruct"}],
            }), patch("ollama_cpu_single_crop.find_images",
                      return_value={"name": name, "father": father}) as selected, \
                 patch.object(Path, "read_bytes", autospec=True,
                              side_effect=lambda p: fake_png_bytes()
                              if p.name == "name.png" else
                              (_ for _ in ()).throw(AssertionError("Read other field"))) as read:
                result = run_single_cpu_crop(
                    "name", "qwen3-vl:2b-instruct", opener=client,
                    output=lambda *a: lines.append(" ".join(map(str,a))),
                )
            self.assertTrue(result)
            selected.assert_called_once_with(scope="front")
            self.assertEqual(read.call_count, 1)
            self.assertEqual(len(client.requests), 1)


    def test_2x_lanczos_enhancement_preserves_unedited_source_in_memory(self):
        original = fake_png_bytes()
        result, source, processed = prepare_visual_crop(original, 2)
        self.assertEqual(source, (220,70))
        self.assertEqual(processed, (440,140))
        self.assertNotEqual(result, original)
        with Image.open(io.BytesIO(result)) as image:
            self.assertEqual(image.size, (440,140))
            self.assertEqual(image.format, "PNG")
        self.assertEqual(fake_png_bytes(), original)

    def test_1x_mode_returns_original_bytes_without_transform(self):
        original = fake_png_bytes()
        result, source, processed = prepare_visual_crop(original, 1)
        self.assertEqual(result, original)
        self.assertEqual(source, processed)

    def test_upscale_rejects_unsupported_factors_and_corrupted_crop(self):
        with self.assertRaises(ValueError):
            prepare_visual_crop(fake_png_bytes(), 4)
        with self.assertRaises((ValueError, OSError)):
            prepare_visual_crop(b"not a valid image", 2)

    def test_enhanced_model_receives_only_selected_crop_no_disk_writes(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"selected.png"
            raw = fake_png_bytes()
            path.write_bytes(raw)
            client = FakeClient([{"message":{"content":"مثالی متن"}}])
            out = []
            with patch("ollama_cpu_single_crop.local_request",
                       return_value={"models":[{"model":"qwen3-vl:2b-instruct"}]}):
                result = run_single_cpu_crop(
                    "current_1", "qwen3-vl:2b-instruct", upscale=2,
                    selected_paths={"current_1":path}, opener=client,
                    timeout_seconds=70,
                    output=lambda *args: out.append(" ".join(map(str,args))),
                )
            self.assertTrue(result)
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(sorted(p.name for p in Path(temp).iterdir()), ["selected.png"])
            self.assertEqual(len(client.requests), 1)
            image_b64 = client.requests[0][2]["messages"][0]["images"][0]
            import base64
            with Image.open(io.BytesIO(base64.b64decode(image_b64))) as image:
                self.assertEqual(image.size, (440,140))
            self.assertIn("IMAGE_MODE: 2x", "\n".join(out))
            self.assertNotIn("مثالی متن", "\n".join(out))

    def test_upscale_invalid_fails_before_private_crop_is_read(self):
        with self.assertRaises(ValueError):
            run_single_cpu_crop(
                "current_1", "qwen3-vl:2b-instruct",
                upscale=3, timeout_seconds=70,
            )


    def test_repeated_urdu_phrase_three_times_is_detected(self):
        output = "ڈاک خانہ، ڈاک خانہ، ڈاک خانہ، ڈاک خانہ"
        self.assertTrue(has_repetition_loop(output))
        self.assertTrue(has_repetition_loop("name name name name"))

    def test_ordinary_urdu_text_not_flagged_as_repetition(self):
        self.assertFalse(has_repetition_loop(
            "بستی مثال، ڈاک خانہ، تحصیل مثال، ضلع مثال"
        ))
        self.assertFalse(has_repetition_loop(
            "ڈاک خانہ مثال، تحصیل مثال، ڈاک خانہ مرکزی"
        ))
        self.assertFalse(has_repetition_loop("EXAMPLE NAME"))

    def test_repeated_urdu_response_is_rejected_without_printing_private_text(self):
        repeated = "ڈاک خانہ، " * 14
        ok, output, reqs = simulate(
            "current_1", {"message": {"content": repeated}},
            show_text=True,
        )
        self.assertFalse(ok)
        self.assertEqual(len(reqs), 1)
        self.assertIn("SINGLE_CROP_UNRELIABLE: REPETITION_LOOP", output)
        self.assertNotIn("SINGLE_CROP_OK", output)
        self.assertNotIn("ڈاک خانہ", output)

    def test_anti_repeat_urdu_decoding_is_opt_in_and_shorter(self):
        image = fake_png_bytes()
        original = cpu_crop_payload("current_1", "qwen3-vl:2b-instruct", image)
        antirepeat = cpu_crop_payload(
            "current_1", "qwen3-vl:2b-instruct", image, anti_repeat=True
        )
        self.assertNotIn("repeat_penalty", original["options"])
        self.assertEqual(original["options"]["num_predict"],160)
        self.assertEqual(antirepeat["options"]["num_predict"],96)
        self.assertEqual(antirepeat["options"]["repeat_penalty"],1.18)
        self.assertEqual(antirepeat["options"]["repeat_last_n"],64)
        self.assertEqual(antirepeat["options"]["num_gpu"],0)
        self.assertNotIn("think",antirepeat)
        self.assertIn("مت دہرائیں",antirepeat["messages"][0]["content"])

    def test_anti_repeat_option_does_not_affect_other_crop_files(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"selected.png"
            raw = fake_png_bytes()
            path.write_bytes(raw)
            client = FakeClient([{"message":{"content":"مثالی متن"}}])
            lines = []
            with patch("ollama_cpu_single_crop.local_request",
                       return_value={"models":[{"model":"qwen3-vl:2b-instruct"}]}):
                result = run_single_cpu_crop(
                    "current_1", "qwen3-vl:2b-instruct", upscale=1,
                    anti_repeat=True, selected_paths={"current_1":path},
                    opener=client, timeout_seconds=70,
                    output=lambda *args: lines.append(" ".join(map(str,args))),
                )
            self.assertTrue(result)
            self.assertEqual(path.read_bytes(),raw)
            self.assertEqual(len(client.requests),1)
            self.assertEqual(client.requests[0][2]["options"]["repeat_penalty"],1.18)
            self.assertIn("ANTI_REPEAT_MODE: EXPERIMENTAL","\n".join(lines))
            self.assertNotIn("مثالی متن","\n".join(lines))


if __name__ == "__main__":
    unittest.main()
