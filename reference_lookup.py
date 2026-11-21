#!/usr/bin/env python3
"""Local-only geographic reference suggestions for independent Urdu CNIC OCR.

Uses supplied Markdown tables WITHOUT treating them as official records.
Never changes OCR text. Never infers an address from a CNIC prefix.
Python standard library only.
"""
import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import unicodedata

SOURCE = Path(__file__).resolve().parent / "reference" / "source"
REGIONS = {
    "1": "خیبر پختونخوا",
    "2": "سابقہ فاٹا / قبائلی اضلاع",
    "3": "پنجاب",
    "4": "سندھ",
    "5": "بلوچستان",
    "6": "اسلام آباد",
    "7": "گلگت بلتستان",
    "8": "آزاد جموں و کشمیر",  # user-supplied: not in the FBR reference checked
}
PUNCTUATION = "،,؛;:()[]{}"


def normalize(value: str) -> str:
    """Normalize for matching only. Preserve the original in all output."""
    value = unicodedata.normalize("NFKC", value)
    value = value.translate(str.maketrans({
        "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ہ", "ة": "ہ",
        "أ": "ا", "إ": "ا", "آ": "ا", "ؤ": "و", "ئ": "ی",
        "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
        "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    }))
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    for ch in PUNCTUATION:
        value = value.replace(ch, " ")
    return " ".join(value.split()).casefold()


def rows(filename: str) -> list[list[str]]:
    path = SOURCE / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing supplied reference file: {path}")
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or re.match(r"^\|[\s|:-]+\|$", line):
            continue
        columns = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if columns and columns[0] in ("شمار", "صوبہ   / خطہ", "صوبہ / خطہ"):
            continue
        # Skip any table header or separator, based on the column content.
        if len(columns) < 3 or not any(ch.isdigit() for ch in columns[0]):
            if not (len(columns) > 1 and re.fullmatch(r"\d{3}", columns[1])):
                continue
        result.append(columns)
    return result


def prefix_hint(three_digits: str) -> dict:
    """Return a historical registration REGION hint, NEVER a postal address."""
    if not re.fullmatch(r"[0-9]{3}", three_digits):
        raise ValueError("Provide only a 3-digit code, not a complete CNIC number.")
    province_hint = REGIONS.get(three_digits[0])
    match = None
    for record in rows("cnic_prefixes.md"):
        if len(record) >= 5 and record[1] == three_digits:
            match = {"district_label": record[3], "division_label": record[4]}
            break
    return {
        "prefix3": three_digits,
        "registration_region_hint": province_hint,
        "historical_district_hint": match,
        "verified_by_nadra": False,
        "is_current_or_permanent_address": False,
        "may_reject_scanned_address": False,
    }


def vocabulary(kind: str) -> list[dict]:
    """Read supplied spellings; preserve metadata for review display."""
    candidates = []
    if kind in ("all", "district", "tehsil"):
        for record in rows("district_tehsil.md"):
            if len(record) >= 4:
                if kind in ("all", "district"):
                    candidates.append({"text": record[2], "kind": "district", "source": "district_tehsil.md"})
                if kind in ("all", "tehsil"):
                    for item in record[3].split("،"):
                        if item.strip():
                            candidates.append({"text": item.strip(), "kind": "tehsil", "source": "district_tehsil.md"})
    if kind in ("all", "locality"):
        for record in rows("locality_names.md"):
            if len(record) >= 6:
                candidates.append({"text": record[1], "kind": "locality", "source": "locality_names.md"})
    if kind in ("all", "chak"):
        for record in rows("chak_suffixes.md"):
            if len(record) >= 7:
                # Slash alternatives are candidates, not evidence of specific villages.
                for item in record[1].split("/"):
                    if item.strip():
                        candidates.append({"text": item.strip(), "kind": "chak_suffix", "source": "chak_suffixes.md"})
    seen = set()
    unique = []
    for item in candidates:
        key = (item["kind"], normalize(item["text"]))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def suggestions(raw_ocr_word: str, kind: str = "all",
                threshold: float = 0.75, limit: int = 5) -> list[dict]:
    """Rank alternatives for HUMAN REVIEW, no address rewrite."""
    query = normalize(raw_ocr_word)
    if not query or len(query) < 3:
        return []
    results = []
    for item in vocabulary(kind):
        score = SequenceMatcher(None, query, normalize(item["text"])).ratio()
        if score >= threshold:
            results.append({
                "source_ocr_text": raw_ocr_word,
                "suggestion": item["text"],
                "category": item["kind"],
                "similarity": round(score, 4),
                "source_table": item["source"],
                "requires_operator_approval": True,
            })
    return sorted(results, key=lambda r: -r["similarity"])[:limit]


def main():
    parser = argparse.ArgumentParser(
        description="Offline, unverified Urdu place-name reference hints; NEVER auto-corrects."
    )
    parser.add_argument("--prefix", help="Only first 3 test digits, never the full CNIC")
    parser.add_argument("--word", help="A single NON-PRIVATE, redacted OCR place name")
    parser.add_argument("--kind", choices=["all", "district", "tehsil", "locality", "chak"], default="all")
    args = parser.parse_args()
    if not args.prefix and not args.word:
        parser.error("Provide --prefix or --word")
    result = {}
    if args.prefix:
        try:
            result["regional_hint"] = prefix_hint(args.prefix)
        except ValueError as exc:
            parser.error(str(exc))
    if args.word:
        result["ocr_original_unchanged"] = args.word
        result["suggestions_for_manual_review"] = suggestions(args.word, args.kind)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
