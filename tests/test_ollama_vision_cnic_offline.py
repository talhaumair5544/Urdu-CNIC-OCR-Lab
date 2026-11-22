"""Synthetic local Ollama vision OCR tests — no real CNIC, identity, network."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from ollama_vision_cnic_offline import (
    HOST, ALLOWED_MODELS, FIELDS, URDU_KEYS,
    assessment, fields_for_scope, find_images, installed_models,
    local_request, make_chat_payload, make_prompt,
    mask_id, parse_vision_text, sanitize_display,
)
from front_precision_crop_gui import FRONT_FIELDS, front_filename
from multi_box_crop_gui import STEPS, step_filename


def fake_front(folder):
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (role, _) in enumerate(FRONT_FIELDS, 1):
        filename = front_filename(i, role)
        Image.new("RGB", (200, 50), "white").save(folder/filename)
        records.append({
            "serial": i, "role":role, "filename":filename,
            "rect":[10, 20, 210, 70],
        })
    (folder/"boxes.json").write_text(json.dumps({
        "kind": "front_three_operator_selected_value_only",
        "box_count": 3, "roles": records,
    }), encoding="utf-8")


def fake_back(folder):
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (area, part) in enumerate(STEPS, 1):
        filename = step_filename(area, part)
        Image.new("RGB", (200, 50), "white").save(folder/filename)
        records.append({
            "serial":i, "address_type":area, "part":part,
            "rect":[10, 20, 210, 70], "crop_filename":filename,
        })
    (folder/"boxes.json").write_text(json.dumps({
        "workflow":"three_current_then_three_permanent_manual_crops",
        "box_count":6, "required_box_count":6,
        "crop_boxes":records,
    }), encoding="utf-8")


class OllamaVisionOfflineTests(unittest.TestCase):
    def test_seven_fields_order_matches_requested_two_sides(self):
        self.assertEqual(fields_for_scope("all"), [
            "name", "father", "cnic",
            "current_1", "current_2", "permanent_1", "permanent_2",
        ])
        self.assertEqual(fields_for_scope("front"), ["name", "father", "cnic"])
        self.assertEqual(fields_for_scope("back"),
                         ["current_1", "current_2", "permanent_1", "permanent_2"])

    def test_heading_boxes_not_ocr_and_address_roles_do_not_mix(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            fake_front(base/"front")
            fake_back(base/"back")
            files = find_images(scope="all", front=base/"front", back=base/"back")
            self.assertEqual(len(files), 7)
            self.assertEqual(files["current_1"].name, "02_current_2.png")
            self.assertEqual(files["current_2"].name, "03_current_3.png")
            self.assertEqual(files["permanent_1"].name, "05_permanent_2.png")
            self.assertEqual(files["permanent_2"].name, "06_permanent_3.png")

    def test_invalid_front_manifest_denies_execution(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            fake_front(base/"front")
            fake_back(base/"back")
            f=base/"front"/"boxes.json"
            record=json.loads(f.read_text(encoding="utf-8"))
            record["roles"][1]["role"]="cnic"
            f.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(ValueError):
                find_images(scope="all", front=base/"front", back=base/"back")

    def test_missing_urdu_crop_denies_execution(self):
        with TemporaryDirectory() as d:
            base=Path(d)
            fake_back(base/"back")
            (base/"back"/"06_permanent_3.png").unlink()
            with self.assertRaises(ValueError):
                find_images(scope="back", back=base/"back")

    def test_prompts_explicitly_forbid_hallucination(self):
        self.assertIn("Do NOT infer missing digits", make_prompt("cnic"))
        self.assertIn("Do NOT complete missing letters", make_prompt("father"))
        self.assertIn("اردو رسم الخط", make_prompt("permanent_2"))
        self.assertIn("چک نمبر", make_prompt("current_2"))
        with self.assertRaises(ValueError):
            make_prompt("unknown")

    def test_request_uses_image_and_only_approved_local_model(self):
        import base64
        payload = make_chat_payload(
            "current_2", model="qwen3-vl:2b-instruct",
            image_bytes=b"fake image bytes", num_predict=130,
        )
        self.assertEqual(payload["model"], "qwen3-vl:2b-instruct")
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["think"])
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertEqual(payload["messages"][0]["images"][0],
                         base64.b64encode(b"fake image bytes").decode())
        self.assertTrue(payload["messages"][0]["content"])

    def test_no_cloud_or_nonvision_model_allowed(self):
        for model in ["qwen3-vl:235b-cloud", "qwen3", "llama3.2", "wrong"]:
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    make_chat_payload("name", model=model, image_bytes=b"jpg")
        self.assertEqual(HOST, "http://127.0.0.1:11434")
        self.assertTrue(all("-cloud" not in m for m in ALLOWED_MODELS))

    def test_local_http_request_restricts_endpoints_and_disables_proxies(self):
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self, size): return b'{"models":[]}'
        class FakeOpener:
            def __init__(self): self.called=None
            def open(self, req, timeout):
                self.called=(req.full_url, req.get_method(), timeout)
                return FakeResponse()
        client=FakeOpener()
        result=local_request("/api/tags", timeout=10, opener=client)
        self.assertEqual(result, {"models":[]})
        self.assertEqual(client.called,
                         ("http://127.0.0.1:11434/api/tags", "GET", 10))
        with self.assertRaises(ValueError):
            local_request("https://external/api", opener=client)

    def test_chat_post_to_only_loopback_url(self):
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self, size): return b'{"message":{"content":"? "}}'
        class FakeOpener:
            def open(self, req, timeout):
                assert req.full_url == "http://127.0.0.1:11434/api/chat"
                assert req.get_method()=="POST"
                data=json.loads(req.data.decode())
                assert data["model"]=="qwen3-vl:4b"
                return FakeResponse()
        payload=make_chat_payload("name", model="qwen3-vl:4b", image_bytes=b"fake")
        response=local_request("/api/chat", payload, opener=FakeOpener())
        self.assertEqual(response["message"]["content"], "? ")

    def test_ocr_urdu_script_is_reported_not_approved(self):
        result=assessment("permanent_2", "چک نمبر ۹۹۸، تحصیل نمونہ")
        self.assertTrue(result["urdu_script_detected"])
        self.assertFalse(result["auto_approved"])
        self.assertFalse(result["allowed_to_save_production"])

    def test_no_digits_or_person_text_printed_by_default(self):
        self.assertIn("[PRIVATE", sanitize_display("name", "Example Name", False))
        self.assertIn("[PRIVATE", sanitize_display("current_1", "چک ۹۹۸", False))
        self.assertNotIn("Example Name", sanitize_display("name", "Example Name", False))
        self.assertNotIn("۹۹۸", sanitize_display("current_1", "چک ۹۹۸", False))

    def test_id_always_masked_even_in_explicit_local_ocr_display(self):
        digits="01234-1234567-8"
        masked=sanitize_display("cnic", digits, True)
        self.assertEqual(masked, "XXXXX-XXXXXXX-X")
        self.assertNotIn("1234567", masked)
        self.assertEqual(mask_id("۱۲۳۴-٥٦"), "XXXX-XX")

    def test_syntactically_valid_id_is_not_verified(self):
        result=assessment("cnic", "01234-1234567-8")
        self.assertTrue(result["cnic_format_only"])
        self.assertFalse(result["allowed_to_save_production"])
        self.assertTrue(result["human_review_required"])

    def test_unreadable_characters_are_reported_unverified(self):
        result=assessment("current_2", "نمبر ؟")
        self.assertTrue(result["has_uncertain_marker"])
        result2=assessment("name", "Test ?")
        self.assertTrue(result2["has_uncertain_marker"])

    def test_local_model_tags_parsed_without_guessing(self):
        models=installed_models({"models":[
            {"name":"qwen3-vl:2b-instruct"},
            {"model":"qwen3-vl:4b"},
            {"model":"qwen3-vl:235b-cloud"},
        ]})
        self.assertEqual(len(models), 3)
        self.assertIn("qwen3-vl:4b", models)

    def test_chat_response_and_seconds(self):
        raw, seconds=parse_vision_text({
            "message":{"content":" ? "}, "total_duration":12750000000,
        })
        self.assertEqual(raw, "?")
        self.assertEqual(seconds, 12.75)
        with self.assertRaises(ValueError):
            parse_vision_text({"message":{}})

    def test_scope_rejects_invalid(self):
        with self.assertRaises(ValueError):
            fields_for_scope("other")


if __name__=="__main__":
    unittest.main()
