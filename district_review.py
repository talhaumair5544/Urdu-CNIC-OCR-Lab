#!/usr/bin/env python3
"""Suggest district spellings only when preceded by a visible 'ضلع' label.

Reference names are user-supplied and not officially verified. This is a
human-review list, never a correction of original OCR or address confirmation.
"""
from difflib import SequenceMatcher
import re

from reference_lookup import normalize, vocabulary


def district_review_suggestions(ocr: str, threshold: float = 0.7,
                                limit: int = 3) -> list[dict]:
    if not 0.0 <= threshold <= 1.0 or limit < 1:
        raise ValueError("Invalid threshold or limit")
    known = vocabulary("district")
    results = []
    observed = [
        x.group(1) for x in re.finditer(r"ضلع\s+([\u0600-\u06ff]+)", ocr)
    ]
    for place in observed:
        normalized = normalize(place)
        # Only flag apparent misspellings: exact known names are not issues.
        if any(normalize(entry["text"]) == normalized for entry in known):
            continue
        ranked = []
        for entry in known:
            similarity = SequenceMatcher(
                None, normalized, normalize(entry["text"])
            ).ratio()
            if similarity >= threshold:
                ranked.append({
                    "observed_text": place,
                    "suggested_district": entry["text"],
                    "similarity_not_ocr_confidence": round(similarity, 4),
                    "reference_source": "user-supplied district_tehsil.md",
                    "reference_officially_verified": False,
                    "operator_review_required": True,
                    "original_ocr_unchanged": True,
                })
        results.extend(sorted(ranked, key=lambda x: -x["similarity_not_ocr_confidence"])[:limit])
    return results
