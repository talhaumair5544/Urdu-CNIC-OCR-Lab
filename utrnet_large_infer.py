#!/usr/bin/env python3
"""Research-only OFFLINE UTRNet-Large line recognizer.

Uses the authors' exact HRNet + DBiLSTM + CTC architecture; source and
weights are separate files stored under ignored models/. No private data
is transmitted or logged. Only ONE Urdu text-line image per --line.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
DEFAULT_UPSTREAM = ROOT / "models" / "upstream" / "UTRNet"
DEFAULT_WEIGHTS = ROOT / "models" / "utrnet-large" / "best_norm_ED.pth"
# All width candidates are divisible by eight: UTRNet-Large HRNet uses 2/4/8
# parallel scale paths. Other widths may cause tensor shape mismatches.
SUPPORTED_WIDTHS = (192, 256, 320, 400)


def glyphs_from_file(path: Path) -> str:
    """Mimic official read.py's concatenation of glyph lines plus a space."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing official UrduGlyphs.txt: {path}")
    chars = "".join(path.read_text(encoding="utf-8-sig").splitlines()) + " "
    if not chars.strip():
        raise ValueError("Urdu glyph vocabulary is empty")
    return chars


def ctc_decode(indices: list[int], vocabulary: str) -> str:
    """CTC greedy decoder: index 0 is blank; successive repeats collapse."""
    prev = None
    decoded = []
    for idx in indices:
        if idx < 0 or idx > len(vocabulary):
            raise ValueError(f"Out-of-range CTC index: {idx}")
        if idx != 0 and idx != prev:
            decoded.append(vocabulary[idx-1])
        prev = idx
    return "".join(decoded)


def build_input(line_path: Path, torch, np, Image, width: int = 400, height: int = 32):
    """Replicate upstream read.py mirror, resizing, normalization and right pad.

    Width=400 is the official reference; smaller multiples-of-eight are
    EXPERIMENTAL and may degrade Urdu recognition.
    """
    if width not in SUPPORTED_WIDTHS or height != 32:
        raise ValueError("Use height 32 and one of the supported experimental widths.")
    with Image.open(line_path) as opened:
        img = opened.convert("L")
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        w, h = img.size
        if w < 8 or h < 8:
            raise ValueError("Text-line crop too small")
        new_w = min(width, max(1, __import__('math').ceil(height * w / h)))
        resized = img.resize((new_w, height), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        # Original NormalizePAD adds right-edge pixel to unused width.
        arr = np.pad(arr, ((0, 0), (0, width - new_w)), mode="edge")
        return torch.from_numpy(arr.copy()).unsqueeze(0).unsqueeze(0)


def forward_fast_no_dropout(model, image):
    """One deterministic DBiLSTM pass using original trained model weights.

    This experimental path bypasses upstream's five stochastic dropout passes.
    It is NOT mathematically equivalent to official model.forward() and may
    change recognition accuracy. Benchmark outputs before choosing deployment.
    """
    visual = model.FeatureExtraction(image)
    visual = model.AdaptiveAvgPool(visual.permute(0, 3, 1, 2)).squeeze(3)
    contextual = model.SequenceModeling(visual)
    return model.Prediction(contextual.contiguous())


def forward_fast_profiled(model, image, clock=perf_counter):
    """Experimental fast inference with CPU stage timings in milliseconds.

    This calls the same layers in the same order as forward_fast_no_dropout.
    Timings do not include model load or image preprocessing.
    """
    times = {}
    t = clock()
    visual = model.FeatureExtraction(image)
    times["hrnet_ms"] = (clock() - t) * 1000
    t = clock()
    visual = model.AdaptiveAvgPool(visual.permute(0, 3, 1, 2)).squeeze(3)
    times["pool_ms"] = (clock() - t) * 1000
    t = clock()
    contextual = model.SequenceModeling(visual)
    times["dbilstm_ms"] = (clock() - t) * 1000
    t = clock()
    prediction = model.Prediction(contextual.contiguous())
    times["ctc_head_ms"] = (clock() - t) * 1000
    return prediction, times


def select_benchmark_widths(img_width: int = 400,
                            compare_widths: list[int] | None = None) -> list[int]:
    """Select repeat-free widths and put the 400px baseline first."""
    if img_width not in SUPPORTED_WIDTHS:
        raise ValueError(f"Unsupported input width {img_width}; choose {SUPPORTED_WIDTHS}")
    if not compare_widths:
        return [img_width]
    if any(width not in SUPPORTED_WIDTHS for width in compare_widths):
        raise ValueError("Unsupported comparison width; use multiples supported by HRNet")
    if len(compare_widths) != len(set(compare_widths)):
        raise ValueError("Duplicate comparison widths are not allowed")
    return [400] + [width for width in compare_widths if width != 400]


def prepare_model_options(num_class: int, img_width: int = 400):
    """Match architecture flags in the authors' official read.py."""
    if img_width not in SUPPORTED_WIDTHS:
        raise ValueError("Unsupported experimental image width")
    return SimpleNamespace(
        FeatureExtraction="HRNet", SequenceModeling="DBiLSTM", Prediction="CTC",
        input_channel=1, output_channel=32, hidden_size=256,
        num_class=num_class, device="cpu", imgH=32, imgW=img_width,
        batch_max_length=100, num_fiducial=20,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real UTRNet-Large on cropped Urdu text lines; local research only")
    parser.add_argument("--line", type=Path, action="append", required=True,
                        help="Local image containing exactly one Urdu text line; repeat for multiple")
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--show-text", action="store_true",
                        help="Print private OCR text locally; do NOT share unredacted output")
    parser.add_argument("--prefix5",
                        help="Optional five-digit historical registration hint; spelling REVIEW only")
    parser.add_argument("--mode", choices=("official", "fast"), default="official",
                        help="official=5 dropout/DBiLSTM passes, fast=single deterministic pass; compare accuracy")
    parser.add_argument("--profile", action="store_true",
                        help="Show fast-mode HRNet, pooling, DBiLSTM and CTC head timings")
    parser.add_argument("--img-width", type=int, choices=SUPPORTED_WIDTHS, default=400,
                        help="Line input width in pixels; 400 is official, others experimental")
    parser.add_argument("--compare-widths", type=int, nargs="+", metavar="WIDTH",
                        help="Compare widths (e.g. 400 320 256) in one model session. "
                             "400-pixel original is always benchmarked first.")
    parser.add_argument("--threads", type=int, default=2,
                        help="CPU threads; default 2 for Android memory and thermals")
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 16:
        parser.error("--threads must be 1..16")
    if args.profile and args.mode != "fast":
        parser.error("--profile requires --mode fast")
    if args.compare_widths and args.mode != "fast":
        parser.error("--compare-widths requires --mode fast")
    try:
        widths = select_benchmark_widths(args.img_width, args.compare_widths)
    except ValueError as exc:
        parser.error(str(exc))
    if args.prefix5:
        from prefix5_hints import hint_for_prefix5
        try:
            hint_for_prefix5(args.prefix5)
        except ValueError as exc:
            parser.error(str(exc))
    if not args.upstream.is_dir() or not (args.upstream / "model.py").is_file():
        parser.error("Upstream UTRNet source missing; run scripts/setup_utrnet_large_termux.sh")
    if not args.weights.is_file() or args.weights.stat().st_size < 1024 * 1024:
        parser.error("Official UTRNet-Large checkpoint is missing or too small; see UTRNET_LARGE_SETUP.md")
    for line in args.line:
        if not line.is_file():
            parser.error(f"Line image does not exist: {line}")
    try:
        import numpy as np
        import torch
        from PIL import Image
    except ImportError as exc:
        parser.error(f"ML runtime missing: {exc}. Install Termux packages python-torch python-pillow python-numpy")
    try:
        torch.set_num_threads(args.threads)
        chars = glyphs_from_file(args.upstream / "UrduGlyphs.txt")
        sys.path.insert(0, str(args.upstream))
        from model import Model  # Official author code, no model architecture changes.
        opts = prepare_model_options(len(chars) + 1, img_width=widths[0])  # + CTC blank.
        model = Model(opts).to("cpu")
        # Never deserialize arbitrary Python objects from an untrusted model.
        state = torch.load(str(args.weights), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.eval()
    except Exception as exc:
        print(f"ERROR: Could not load official Large model: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print("Official UTRNet-Large HRNet/DBiLSTM/CTC checkpoint loaded on CPU.")
    print(f"Inference mode: {args.mode}; threads: {args.threads}")
    if args.mode == "fast":
        print("EXPERIMENTAL: 1 deterministic LSTM pass instead of official 5 stochastic passes.")
        print("Accuracy may change: compare with --mode official before trusting results.")
    print("No Tesseract, no network requests, no private outputs saved.")
    for index, line in enumerate(args.line, start=1):
        baseline_400 = None
        baseline_time_ms = None
        for width in widths:
            try:
                img = build_input(line, torch, np, Image, width=width)
                # Original evaluation path has stochastic temporal dropout.
                # Seed for a reproducible single-sample benchmark.
                np.random.seed(0)
                torch.manual_seed(0)
                start = perf_counter()
                stages = None
                with torch.inference_mode():
                    if args.profile:
                        output, stages = forward_fast_profiled(model, img)
                    else:
                        output = (
                            forward_fast_no_dropout(model, img)
                            if args.mode == "fast" else model(img)
                        )
                    top = output.argmax(dim=2)[0].tolist()
                elapsed_ms = (perf_counter() - start) * 1000
                decoded = ctc_decode(top, chars)
            except Exception as exc:
                print(f"Line {index}, width {width}: ERROR ({type(exc).__name__}): {exc}")
                return 2

            print(f"Line {index}, width {width}: {len(decoded)} characters, "
                  f"{elapsed_ms:.1f} ms CPU inference")
            if width == 400 and args.compare_widths:
                baseline_400 = decoded
                baseline_time_ms = elapsed_ms
                print("  Original width-400 reference for exact-text comparison")
            elif args.compare_widths and baseline_400 is not None:
                same_text = decoded == baseline_400
                factor = baseline_time_ms / elapsed_ms if elapsed_ms > 0 else 0
                print(f"  Same OCR text as width 400: {same_text}; "
                      f"observed speed ratio: {factor:.2f}x")
                if not same_text:
                    print("  WARNING: output changed; verify against actual image, "
                          "do not auto-select this width.")
            if stages is not None:
                print("  PROFILE fast-mode stage timings:")
                for stage, ms in stages.items():
                    print(f"    {stage}: {ms:.1f} ms")
                print("  Timings exclude model load and image preprocessing.")
            if args.show_text:
                print("  PRIVATE OCR:", decoded if decoded else "[empty result]")
                from urdu_admin_label_review import tehsil_label_suggestions
                label_proposals = tehsil_label_suggestions(decoded, args.prefix5)
                if label_proposals:
                    print("  Administrative label suggestions (REVIEW ONLY):")
                    for item in label_proposals:
                        print(f"   '{item['observed_label']}' -> '{item['suggested_label']}' "
                              f"(observed tehsil: {item['observed_tehsil']})")
                if args.prefix5:
                    from post_office_review import suggested_post_offices
                    proposals = suggested_post_offices(decoded, args.prefix5)
                    if proposals:
                        print("  Unverified post-office spelling suggestions (REVIEW ONLY):")
                        for item in proposals:
                            print(f"   '{item['observed_text']}' -> '{item['candidate']}' "
                                  f"(similarity {item['similarity_not_confidence']:.2f})")
                    else:
                        print("  No post-office spelling suggestions supported by visible OCR.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
