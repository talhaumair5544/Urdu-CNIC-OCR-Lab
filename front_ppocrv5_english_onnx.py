#!/usr/bin/env python3
"""Windows/local PP-OCRv5 English ONNX textline recognizer for front CNIC crops.

Standalone offline recognizer after official model installation. One FIELD
crop each: Name, Father Name or 13-digit CNIC number. Not a full-card detector.
No network, no identity/address recording, no database writes, no auto-approval.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "ppocrv5-english" / "inference.onnx"
DEFAULT_YAML = ROOT / "models" / "ppocrv5-english" / "inference.yml"
HEIGHT = 48
KINDS = ("name", "father", "cnic", "digits")


def read_characters(yaml_path: Path) -> list[str]:
    """Use the matching author's inference.yml dictionary, never a guessed charset."""
    import yaml
    metadata = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8-sig"))
    if not isinstance(metadata, dict):
        raise ValueError("Invalid official recognition metadata")
    post = metadata.get("PostProcess") or {}
    if post.get("name") != "CTCLabelDecode":
        raise ValueError("Expected Paddle CTCLabelDecode metadata")
    chars = post.get("character_dict")
    if not isinstance(chars, list) or len(chars) < 60 or len(chars) > 2000:
        raise ValueError("Unexpected official English character dictionary")
    if any(not isinstance(ch, str) or not ch for ch in chars):
        raise ValueError("Invalid character dictionary entry")
    return chars


def alphabet_for_classes(chars: list[str], classes: int) -> list[str]:
    # Paddle CTC blank is class 0. For models that have use_space_char=True,
    # the model adds an extra space symbol at the end when not already present.
    if classes == len(chars) + 1:
        return chars
    if classes == len(chars) + 2 and " " not in chars:
        return chars + [" "]
    raise ValueError(
        f"ONNX classes={classes}; metadata symbols={len(chars)}; "
        "model and dictionary incompatible; no guessing allowed."
    )


def decode_ctc(ids, charset: list[str], nclasses: int) -> str:
    glyphs = alphabet_for_classes(charset, nclasses)
    previous = None
    result = []
    for number in ids:
        number = int(number)
        if number < 0 or number >= nclasses:
            raise ValueError("Invalid CTC class index")
        if number > 0 and number != previous:
            result.append(glyphs[number - 1])
        previous = number
    return "".join(result)


def parse_cnic(raw: str) -> dict:
    """Check format only, never claim verified identity or correct digits."""
    cleaned = " ".join(raw.split())
    if re.fullmatch(r"[0-9]{5}-[0-9]{7}-[0-9]", cleaned):
        digits = cleaned.replace("-", "")
        syntactically_valid = True
    elif re.fullmatch(r"[0-9]{13}", cleaned):
        digits = cleaned
        syntactically_valid = True
    else:
        digits = ""
        syntactically_valid = False
    return {
        "format_5_7_1_or_13_digits": syntactically_valid,
        "has_correct_digit_count": syntactically_valid,
        "human_original_image_verification_required": True,
        "verified_person_identity": False,
        "digits": digits,  # Callers must redact before displaying/logging.
    }


def input_width(width: int, height: int, max_width: int,
                fixed_width: int | None = None) -> int:
    if width < 8 or height < 8:
        raise ValueError("Crop is too small")
    if max_width < 320 or max_width > 3200 or max_width % 32:
        raise ValueError("max-width must be 320..3200 and multiple of 32")
    if fixed_width is not None:
        if fixed_width < 64 or fixed_width > 3200:
            raise ValueError("Unsupported ONNX fixed input width")
        return fixed_width
    import math
    wanted = math.ceil((HEIGHT * width / height) / 32) * 32
    return min(max_width, max(320, wanted))


def preprocess(image_path: Path, target_width: int, np, Image):
    """Official RecResizeImg style: BGR float32, [-1, 1], right zero-pad."""
    import math
    with Image.open(image_path) as original:
        rgb = original.convert("RGB")
        w, h = rgb.size
        if min(w, h) < 8:
            raise ValueError("Crop too small")
        resized_w = min(target_width, max(1, math.ceil(HEIGHT * w / h)))
        scaled = rgb.resize((resized_w, HEIGHT), Image.Resampling.BILINEAR)
        arr = np.asarray(scaled, dtype=np.float32)
        bgr = arr[:, :, ::-1].copy()
        normalized = (bgr.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
        tensor = np.zeros((1, 3, HEIGHT, target_width), dtype=np.float32)
        tensor[0, :, :, :resized_w] = normalized
    return tensor


def run_recognizer(session, chars: list[str], image_path: Path,
                   max_width: int, np, Image) -> tuple[str, float]:
    image_info = session.get_inputs()
    if len(image_info) != 1:
        raise ValueError("Expected exactly one ONNX image input")
    input_info = image_info[0]
    shape = input_info.shape
    if len(shape) != 4 or (isinstance(shape[1], int) and shape[1] != 3):
        raise ValueError(f"Unsupported ONNX input shape {shape}")
    if isinstance(shape[2], int) and shape[2] != HEIGHT:
        raise ValueError(f"Expected recognition height {HEIGHT}, got {shape}")
    with Image.open(image_path) as img:
        target_width = input_width(img.width, img.height, max_width,
                                   shape[3] if isinstance(shape[3], int) else None)
    inp = preprocess(image_path, target_width, np, Image)
    start = perf_counter()
    predictions = session.run(None, {input_info.name: inp})
    milliseconds = (perf_counter() - start) * 1000
    if not predictions:
        raise ValueError("Model produced no outputs")
    result = np.asarray(predictions[0])
    if result.ndim != 3 or result.shape[0] != 1:
        raise ValueError(f"Unexpected ONNX prediction shape {result.shape}")
    ids = result[0].argmax(axis=1)
    return decode_ctc(ids, chars, result.shape[2]), milliseconds


def doctor(model: Path, yaml_file: Path) -> int:
    print("WINDOWS OFFLINE FRONT OCR DOCTOR")
    try:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image
        import yaml
        print("Python packages OK. ONNX Runtime:", ort.__version__)
        print("CPUExecutionProvider available:",
              "CPUExecutionProvider" in ort.get_available_providers())
        if not model.is_file() or model.stat().st_size < 6_000_000:
            raise FileNotFoundError(f"Missing official ONNX weights: {model}")
        chars = read_characters(yaml_file)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(model), sess_options=opts, providers=["CPUExecutionProvider"],
        )
        print("Official English ONNX loaded. Input:", session.get_inputs()[0].shape)
        output = session.get_outputs()[0]
        print("Output shape:", output.shape)
        if len(output.shape) != 3:
            raise ValueError("Expected CTC time/classes output")
        if isinstance(output.shape[2], int):
            alphabet_for_classes(chars, output.shape[2])
        print("MODEL READY; crop fields separately for Name / Father / CNIC.")
        print("No personal image was accessed or uploaded.")
        return 0
    except (ValueError, ImportError, FileNotFoundError, RuntimeError, Exception) as exc:
        print(f"NOT READY: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline English front CNIC line OCR, original-image review required"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--doctor", action="store_true", help="Check runtime and official model")
    group.add_argument("--name", type=Path, help="Local cropped front Name field image")
    group.add_argument("--father", type=Path, help="Local cropped front Father Name field image")
    group.add_argument("--cnic", type=Path, help="Local cropped 13-digit CNIC field image")
    group.add_argument("--digits", type=Path, help="Local cropped back-side Chak digits (1-6 digit OCR)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_YAML)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--show-text", action="store_true",
                        help="Reveal private OCR locally; never share raw results")
    a = parser.parse_args()
    if a.doctor:
        return doctor(a.model, a.metadata)
    if not 1 <= a.threads <= 32:
        parser.error("Threads must be 1..32")
    image_path, kind = (
        (a.name, "name") if a.name is not None else
        (a.father, "father") if a.father is not None else
        (a.cnic, "cnic") if a.cnic is not None else (a.digits, "digits")
    )
    if not image_path.is_file():
        parser.error(f"Private local crop missing: {image_path}")
    if not a.model.is_file() or not a.metadata.is_file():
        parser.error("Run Windows setup to download the official English ONNX model")
    try:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image
        chars = read_characters(a.metadata)
        options = ort.SessionOptions()
        options.intra_op_num_threads = a.threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(a.model), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        raw, time_ms = run_recognizer(
            session, chars, image_path, a.max_width, np, Image
        )
    except Exception as exc:
        print(f"OCR ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"OFFLINE FRONT OCR [{kind}] chars={len(raw)}, inference={time_ms:.1f}ms")
    print("No external OCR API; no image or output stored by the script.")
    if kind == "cnic":
        verdict = parse_cnic(raw)
        print("CNIC format 5-7-1 or 13 digits:", verdict["format_5_7_1_or_13_digits"])
        print("OCR digit content unverified; manually compare all 13 image digits.")
    elif kind == "digits":
        clean = raw.strip()
        print("Chak digits shape 1..6 ASCII:", bool(re.fullmatch(r"[0-9]{1,6}", clean)))
        print("DIGIT OCR IS UNVERIFIED; check each digit against ORIGINAL IMAGE. No automated correction.")
    else:
        print("Name spelling is unverified. Do not infer/correct a person's name using geography.")
    if a.show_text:
        print("PRIVATE RAW OCR:", raw if raw else "[empty]")
    print("NO AUTO SAVE or identity confirmation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
