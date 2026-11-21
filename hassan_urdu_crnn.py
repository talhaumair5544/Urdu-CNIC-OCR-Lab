#!/usr/bin/env python3
"""Fully local, research-only multi-font Urdu Nastaliq CRNN OCR benchmark.

Original public pretrained line model by Mohammad Hassan (2026, MIT), trained
on MMU-OCR-21 Naskh/Nastaleeq/Tehreer. Faithful line preprocessing
(32x384 grayscale), ResNet18 + BiLSTM + CTC, using pure torch only.
Images/OCR never leave the Android device or get saved by this script.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "models" / "hassan-urdu-crnn-line" / "best_urdu_crnn_lines.pth"
DEFAULT_VOCAB = ROOT / "reference" / "models" / "hassan_urdu_line_vocab.json"
MODEL_IMAGE_SIZE = (32, 384)  # height, width: original upstream line inference


def read_vocabulary(path: Path) -> dict[int, str]:
    source = json.loads(path.read_text(encoding="utf-8"))
    mapping = source.get("idx2char")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Original line OCR idx2char vocabulary is missing")
    decoder = {int(key): str(value) for key, value in mapping.items()}
    if sorted(decoder) != list(range(len(decoder))) or decoder.get(0) not in ("",):
        raise ValueError("Vocabulary must be contiguous indices 0..N-1 with blank at 0")
    if len(decoder) != 145:
        raise ValueError(f"Unexpected line model vocabulary size {len(decoder)}")
    return decoder


def prepare_image(path: Path, torch, np, Image):
    """Mirror author's PIL Resize -> ToTensor -> Normalize for grayscale."""
    with Image.open(path) as image:
        gray = image.convert("L")
        if min(gray.size) < 8:
            raise ValueError("Text-line image is too small")
        resized = gray.resize(
            (MODEL_IMAGE_SIZE[1], MODEL_IMAGE_SIZE[0]),
            Image.Resampling.BILINEAR,
        )
        values = np.asarray(resized, dtype=np.float32) / 255.0
        values = (values - 0.5) / 0.5
        return torch.from_numpy(values.copy()).unsqueeze(0).unsqueeze(0)


def greedy_ctc(indices, mapping: dict[int, str]) -> str:
    """Official author's collapse adjacent repeat tokens / skip blank index 0."""
    result = []
    previous = None
    for value in indices:
        idx = int(value)
        if idx not in mapping:
            raise ValueError(f"Model CTC index outside trained vocabulary: {idx}")
        if idx != 0 and idx != previous:
            result.append(mapping[idx])
        previous = idx
    return "".join(result).strip()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run original multi-font Urdu ResNet18+BiLSTM CTC line OCR offline"
    )
    parser.add_argument("--line", type=Path, action="append", required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--show-text", action="store_true",
                        help="Display private OCR text locally; redact before sharing")
    args = parser.parse_args()
    if not 1 <= args.threads <= 16:
        parser.error("--threads must be between 1 and 16")
    if not args.weights.is_file():
        parser.error("Model weights not downloaded; run bash scripts/setup_hassan_urdu_crnn_termux.sh")
    if args.weights.stat().st_size < 20_000_000:
        parser.error("Weights unexpectedly small; aborting rather than trusting model")
    for path in args.line:
        if not path.is_file():
            parser.error(f"CNIC text line image not found: {path}")
    try:
        import numpy as np
        import torch
        from PIL import Image
        from hassan_crnn_puretorch import EnhancedUrduCRNN

        decoder = read_vocabulary(args.vocab)
        torch.set_num_threads(args.threads)
        model = EnhancedUrduCRNN(vocab_size=len(decoder)).to("cpu")
        # Never execute arbitrary pickle from a third-party checkpoint.
        checkpoint = torch.load(str(args.weights), map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get("model_state_dict"), dict):
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            raise ValueError("Unknown checkpoint structure: expected state_dict")
        model.load_state_dict(state_dict, strict=True)
        model.eval()
    except Exception as exc:
        print(f"ERROR loading Urdu CRNN: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Never disable weights_only or strict checkpoint matching to bypass this.", file=sys.stderr)
        return 2

    print("Hassan Multi-Font Urdu CRNN line model loaded (ResNet18/BiLSTM/CTC).")
    print("Original author line size: 32x384. CPU threads:", args.threads)
    print("No Tesseract, PaddleOCR, UTRNet, Indra or network requests.")
    print("OCR text is not saved or auto-corrected. Benchmark is NOT validation.")
    for index, path in enumerate(args.line, start=1):
        try:
            image = prepare_image(path, torch, np, Image)
            start = perf_counter()
            with torch.inference_mode():
                predicted = model(image).argmax(dim=2)[:, 0].tolist()
            milliseconds = (perf_counter() - start) * 1000
            text = greedy_ctc(predicted, decoder)
        except Exception as exc:
            print(f"Line {index}: ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(f"Line {index}: {len(text)} chars, {milliseconds:.1f} ms CPU inference")
        if args.show_text:
            print("  PRIVATE OCR:", text or "[empty]")
    print("Compare all names and digits directly with the original CNIC image.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
