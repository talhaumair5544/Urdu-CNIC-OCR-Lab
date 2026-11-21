#!/usr/bin/env python3
"""Evidence-based, review-only Urdu post-office spelling alternatives.

User-provided non-official Pakistan post office references are search aids,
NOT a substitute for the address actually printed on a CNIC. Never changes OCR.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import re

from prefix5_hints import hint_for_prefix5
from reference_lookup import normalize, rows


def compact(text: str) -> str:
    """Drop spaces for matching common Nastaliq OCR segmentation errors."""
    return "".join(normalize(text).split())


def supplied_post_offices(prefix5: str) -> list[dict]:
    hint = hint_for_prefix5(prefix5)
    district = hint.get("historical_district_hint")
    if not district:
        return []
    district_name = normalize(district["district_label"].split("(")[0])
    candidates = []
    for row in rows("post_offices.md"):
        # Source table: serial, province, district, GPO postcode, names
        if len(row) < 5 or normalize(row[2]) != district_name:
            continue
        for fragment in row[4].split("،"):
            name = re.sub(r"\([^)]*\)", "", fragment).strip().strip("۔")
            # Source's place-name list includes parentheses with postal codes.
            if name and len(compact(name)) >= 4:
                candidates.append({
                    "name": name,
                    "source": "user-supplied post_offices.md",
                    "verified": False,
                })
    seen = set()
    result = []
    for item in candidates:
        key = compact(item["name"])
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def best_visible_span(ocr_text: str, candidate: str) -> tuple[float, str]:
    tokens = re.findall(r"[\u0600-\u06ff]+", ocr_text)
    tokens = [word for word in tokens if compact(word)]
    best_score = 0.0
    best_span = ""
    target = compact(candidate)
    if len(target) < 4:
        return 0.0, ""
    for length in range(1, min(5, len(tokens)) + 1):
        for start in range(len(tokens) - length + 1):
            fragment = " ".join(tokens[start:start+length])
            observed = compact(fragment)
            if not observed:
                continue
            # Prevent a short substring matching a longer unrelated name.
            ratio = min(len(observed), len(target)) / max(len(observed), len(target))
            if ratio < 0.70:
                continue
            score = SequenceMatcher(None, observed, target).ratio()
            if score > best_score:
                best_score, best_span = score, fragment
    return best_score, best_span


def suggested_post_offices(ocr_text: str, prefix5: str,
                           threshold: float = 0.86, limit: int = 5) -> list[dict]:
    if not 0 <= threshold <= 1 or limit < 1:
        raise ValueError("Threshold must be 0..1; limit must be positive")
    found = []
    for entry in supplied_post_offices(prefix5):
        score, span = best_visible_span(ocr_text, entry["name"])
        if span and score >= threshold:
            found.append({
                "observed_text": span,
                "candidate": entry["name"],
                "similarity_not_confidence": round(score, 4),
                "data_source": entry["source"],
                "verified": False,
                "operator_review_required": True,
                "original_ocr_unchanged": True,
                "prefix_only_registration_hint": True,
            })
    return sorted(found, key=lambda entry: -entry["similarity_not_confidence"])[:limit]
