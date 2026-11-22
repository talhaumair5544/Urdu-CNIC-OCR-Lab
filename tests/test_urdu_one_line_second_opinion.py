"""Synthetic no-private-data tests for UTRNet Urdu second opinion."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io
import unittest

from PIL import Image

from urdu_one_line_second_opinion import (
    APPROVED_FIELDS, format_safe_result,
    run_utrnet_one, verify_local_model,
)


class UtrnetSingleLineTests(unittest.TestCase):
    def test_only_four_urdu_text_roles_approved(self):
        self.assertEqual(APPROVED_FIELDS,
                         ("current_1","current_2","permanent_1","permanent_2"))
        with self.assertRaises(ValueError):
            run_utrnet_one("cnic")
        with self.assertRaises(ValueError):
            run_utrnet_one("name")

    def test_missing_weights_fails_before_crop_is_opened(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            upstream=root/"upstream"
            upstream.mkdir()
            (upstream/"model.py").write_text("# dummy")
            (upstream/"UrduGlyphs.txt").write_text("a")
            with self.assertRaises(FileNotFoundError):
                verify_local_model(upstream,root/"missing.pth")

    def test_private_result_hidden_by_default(self):
        out=[]
        ok=format_safe_result(
            "current_1","مثالی نجی پتا",0.25,0.45,False,
            output=lambda *a:out.append(" ".join(map(str,a)))
        )
        data="\n".join(out)
        self.assertTrue(ok)
        self.assertIn("INFERENCE_SECONDS: 0.450",data)
        self.assertIn("[PRIVATE OCR HIDDEN]",data)
        self.assertNotIn("مثالی نجی پتا",data)

    def test_private_result_only_on_explicit_local_show(self):
        out=[]
        ok=format_safe_result(
            "current_1","مثالی نجی پتا",0.3,0.4,True,
            output=lambda *a:out.append(" ".join(map(str,a)))
        )
        self.assertTrue(ok)
        self.assertIn("مثالی نجی پتا","\n".join(out))

    def test_blank_ocr_must_not_count_as_success(self):
        self.assertFalse(format_safe_result(
            "current_1","",0.3,0.4,False,output=lambda *a:None
        ))

    def test_one_validated_crop_and_mock_utrnet_execution(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            upstream=root/"code"
            upstream.mkdir()
            (upstream/"model.py").write_text("# fake")
            (upstream/"UrduGlyphs.txt").write_text("اب")
            weights=root/"weights.pth"
            weights.write_bytes(b"x"*(1024*1024+1))
            selected=root/"current.png"
            Image.new("RGB",(488,49),"white").save(selected)
            other=root/"other.png"
            Image.new("RGB",(488,49),"black").save(other)
            observed=[]
            out=[]
            ok=run_utrnet_one(
                "current_1",
                upstream=upstream, weights=weights,
                paths={"current_1":selected,"permanent_2":other},
                recognizer=lambda path: (
                    observed.append(path) or "مثالی پتا",0.532
                ),
                output=lambda *a:out.append(" ".join(map(str,a))),
            )
            self.assertTrue(ok)
            self.assertEqual(observed,[selected])
            self.assertIn("INFERENCE_SECONDS: 0.532","\n".join(out))
            self.assertEqual(len(list(root.iterdir())),4)
            self.assertNotIn("مثالی پتا","\n".join(out))

    def test_parameter_validation_before_model_loading(self):
        with self.assertRaises(ValueError):
            run_utrnet_one("current_1",mode="unknown")
        with self.assertRaises(ValueError):
            run_utrnet_one("current_1",width=999)
        with self.assertRaises(ValueError):
            run_utrnet_one("current_1",threads=99)

    def test_existing_approved_crop_path_required(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            upstream=root/"code"
            upstream.mkdir()
            (upstream/"model.py").write_text("# fake")
            (upstream/"UrduGlyphs.txt").write_text("اب")
            weights=root/"weights.pth"
            weights.write_bytes(b"x"*(1024*1024+1))
            with self.assertRaises(FileNotFoundError):
                run_utrnet_one(
                    "current_1", upstream=upstream, weights=weights,
                    paths={"current_1":root/"missing.png"},
                    recognizer=lambda x:("x",0.1),
                )

    def test_preview_not_opened_by_default(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            upstream=root/"code"
            upstream.mkdir()
            (upstream/"model.py").write_text("# fake")
            (upstream/"UrduGlyphs.txt").write_text("اب")
            weights=root/"weights.pth"
            weights.write_bytes(b"x"*(1024*1024+1))
            selected=root/"selected.png"
            Image.new("RGB",(488,49),"white").save(selected)
            with patch("urdu_one_line_second_opinion.open_local_preview",
                       side_effect=AssertionError("GUI must not open")):
                ok=run_utrnet_one(
                    "current_1", upstream=upstream, weights=weights,
                    paths={"current_1":selected}, preview=False,
                    recognizer=lambda x:("مثالی",0.1),output=lambda *a:None
                )
            self.assertTrue(ok)

    def test_preview_explicit_and_selected_role_only(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            upstream=root/"code"
            upstream.mkdir()
            (upstream/"model.py").write_text("# fake")
            (upstream/"UrduGlyphs.txt").write_text("اب")
            weights=root/"weights.pth"
            weights.write_bytes(b"x"*(1024*1024+1))
            selected=root/"selected.png"
            Image.new("RGB",(488,49),"white").save(selected)
            with patch("urdu_one_line_second_opinion.open_local_preview") as preview:
                ok=run_utrnet_one(
                    "current_1", upstream=upstream, weights=weights,
                    paths={"current_1":selected}, preview=True,
                    recognizer=lambda x:("مثالی",0.1),output=lambda *a:None
                )
            self.assertTrue(ok)
            preview.assert_called_once_with(selected)


if __name__=="__main__":
    unittest.main()
