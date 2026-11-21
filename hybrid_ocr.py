#!/usr/bin/env python3
"""Independent Urdu CNIC back-image OCR baseline + safe geographic suggestions.

Phase 2: Uses the existing Termux Tesseract baseline (urd+eng) and the
user-supplied reference index. PaddleOCR neural runtime is NOT installed here.
No images, complete CNIC numbers or OCR text leave the phone.
"""
import argparse
from difflib import SequenceMatcher
from pathlib import Path
import re
import shutil
import subprocess
import sys

from ocr_cli import recognize
from prefix5_hints import hint_for_prefix5
from reference_lookup import normalize, vocabulary


def visible_tokens(text: str) -> list[str]:
    """Read tokens actually present in OCR text, not inferred address fields."""
    return [
        token for token in re.findall(r"\w+", text, flags=re.UNICODE)
        if any("\u0600" <= char <= "\u06ff" for char in token)
    ]


def match_in_observed_text(observed: str, candidate: str) -> tuple[float, str]:
    """Return (similarity, OCR evidence span); never return an inferred span."""
    words = visible_tokens(observed)
    candidate_norm = normalize(candidate)
    if not candidate_norm or not words:
        return (0.0, "")
    target_word_count = len(candidate_norm.split())
    best_score, best_span = 0.0, ""
    for count in range(max(1, target_word_count - 1), target_word_count + 2):
        for start in range(0, len(words) - count + 1):
            span = " ".join(words[start:start + count])
            value = normalize(span)
            if not value:
                continue
            score = SequenceMatcher(None, value, candidate_norm).ratio()
            if score > best_score:
                best_score, best_span = score, span
    return (best_score, best_span)


def review_candidates(raw_text: str, prefix5: str | None = None,
                      max_results: int = 8) -> list[dict]:
    """Prioritize historical local spellings but permit visible out-of-region text.

    Output is *review only*, never a correction or geographic confirmation.
    """
    if not visible_tokens(raw_text):
        return []
    entries: list[dict] = []
    if prefix5:
        hint = hint_for_prefix5(prefix5)
        district = hint.get("historical_district_hint")
        if district:
            entries.append({
                "text": district["district_label"].split("(")[0].strip(),
                "category": "historical_registration_district",
                "source": "cnic_prefixes.md",
                "regional_priority": True,
            })
        for tehsil in hint["tehsil_vocabulary_in_supplied_district"]:
            entries.append({
                "text": tehsil, "category": "tehsil",
                "source": "district_tehsil.md", "regional_priority": True,
            })
        for place in hint["supplied_locality_candidates"]:
            entries.append({
                "text": place["place_name"], "category": "locality",
                "source": "locality_names.md", "regional_priority": True,
            })
    # Fallback is crucial: present/permanent address can differ from registration.
    for kind in ("district", "locality"):
        for value in vocabulary(kind):
            entries.append({
                "text": value["text"], "category": value["kind"],
                "source": value["source"], "regional_priority": False,
            })
    # Keep categories separate, while eliminating duplicate region/global names.
    deduplicated = {}
    for entry in entries:
        key = (normalize(entry["text"]), entry["category"])
        if key not in deduplicated or entry["regional_priority"]:
            deduplicated[key] = entry

    hits = []
    for entry in deduplicated.values():
        score, span = match_in_observed_text(raw_text, entry["text"])
        threshold = 0.76 if entry["regional_priority"] else 0.93
        if score < threshold or not span:
            continue
        hits.append({
            "visible_ocr_span": span,
            "candidate": entry["text"],
            "category": entry["category"],
            "reference_similarity": round(score, 3),
            "regional_priority": entry["regional_priority"],
            "source": entry["source"],
            "requires_operator_review": True,
            "changes_original_ocr": False,
        })
    return sorted(
        hits,
        key=lambda hit: (-hit["reference_similarity"], -int(hit["regional_priority"]),
                         hit["category"], hit["candidate"]),
    )[:max_results]


def check_dependencies() -> tuple[bool, str]:
    if not shutil.which("tesseract"):
        return False, "Tesseract missing: pkg install tesseract -y"
    result = subprocess.run(
        ["tesseract", "--list-langs"], capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=False,
    )
    languages = set(result.stdout.splitlines()[1:])
    missing = sorted({"urd", "eng"} - languages)
    if missing:
        return False, f"Missing OCR language data: {', '.join(missing)}. Run tesseract --list-langs"
    return True, ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CNIC back Urdu OCR + prioritized reference-review candidates"
    )
    parser.add_argument("--image", type=Path, required=True,
                        help="Local image on phone; never sent to a server")
    parser.add_argument("--prefix5",
                        help="Optional 5-digit registration hint only; no full CNIC")
    parser.add_argument("--show-raw", action="store_true",
                        help="Display PRIVATE OCR text in local terminal (do not share unredacted)")
    parser.add_argument("--psm", type=int, nargs="+", default=[6, 11],
                        help="Tesseract page segmentation modes: default 6 11")
    args = parser.parse_args()
    if args.prefix5:
        try:
            hint_for_prefix5(args.prefix5)
        except ValueError as error:
            parser.error(str(error))
    image = args.image.expanduser()
    if not image.is_file():
        parser.error(f"No image found: {image}")
    ok, problem = check_dependencies()
    if not ok:
        print("ERROR:", problem, file=sys.stderr)
        return 2

    print("Independent OCR research only; no files uploaded or saved.")
    if args.prefix5:
        hint = hint_for_prefix5(args.prefix5)
        district = hint["historical_district_hint"]
        print("Registration prefix hint:", args.prefix5)
        print("Historical district hint:", district["district_label"] if district else "unknown")
        print("Prefix alone is NOT evidence of an address.")

    any_output = False
    for psm in args.psm:
        result = recognize(image, "urd+eng", psm)
        print(f"\n=== Back-side Tesseract baseline | PSM {psm} ===")
        if result["error"]:
            print("OCR engine error:", result["error"])
            continue
        raw_text = result["text"]
        any_output |= bool(raw_text)
        print("Recognized characters:", len(raw_text))
        print("Recognized Urdu tokens:", len(visible_tokens(raw_text)))
        if args.show_raw:
            print("PRIVATE RAW OCR (local display only):")
            print(raw_text or "[nothing recognized]")
        print("Geographic review candidates (not confirmed addresses):")
        suggestions = review_candidates(raw_text, args.prefix5)
        if suggestions:
            for match in suggestions:
                suffix = "regional-priority" if match["regional_priority"] else "national-fallback"
                print(f"  {match['candidate']} [{match['category']}, similarity={match['reference_similarity']}, {suffix}]")
                if args.show_raw:
                    print("     Observed text:", match["visible_ocr_span"])
        else:
            print("  None. Do not fill missing address values from prefix.")
    return 0 if any_output else 1


if __name__ == "__main__":
    raise SystemExit(main())
