#!/usr/bin/env python3
"""Evidence-only Urdu administrative-label OCR review.

Never auto-corrects printed CNIC text. It proposes "تحصیل" when OCR
misreads the label AND a visually observed following place name is
found in a user-supplied tehsil vocabulary. Registration prefix only
prioritizes candidates; it is NOT evidence of residential address.
"""
from difflib import SequenceMatcher
import re

from prefix5_hints import hint_for_prefix5
from reference_lookup import normalize, vocabulary

LABEL = "تحصیل"
_MIN_LABEL_SIMILARITY = 0.55


def urdu_words(text: str) -> list[str]:
    """Word tokens from OCR; digits, identifiers and punctuation are ignored."""
    return re.findall(r"[\u0621-\u06d3]+", text)


def tehsil_label_suggestions(text: str, prefix5: str | None = None) -> list[dict]:
    """Suggest label spellings from text evidence; never change original text."""
    tokens = urdu_words(text)
    if len(tokens) < 2:
        return []

    # Search the nation-wide list so visible addresses outside the CNIC
    # registration region are not rejected.
    known = {normalize(item["text"]) for item in vocabulary("tehsil")}
    regional = set()
    if prefix5 is not None:
        region = hint_for_prefix5(prefix5)
        regional = {
            normalize(name) for name in region["tehsil_vocabulary_in_supplied_district"]
        }

    matches = []
    seen = set()
    for idx in range(len(tokens)-1):
        observed_label = tokens[idx]
        score = SequenceMatcher(None, normalize(observed_label), normalize(LABEL)).ratio()
        if score < _MIN_LABEL_SIMILARITY or normalize(observed_label) == normalize(LABEL):
            continue

        # Explicitly require the next 1 or 2 observed words to be a supplied
        # tehsil name: fuzzy labels cannot be inferred from a prefix alone.
        for length in (2, 1):
            if idx + 1 + length > len(tokens):
                continue
            observed_place = " ".join(tokens[idx+1: idx+1+length])
            normalized_place = normalize(observed_place)
            if normalized_place not in known:
                continue
            key = (idx, observed_label, observed_place)
            if key not in seen:
                matches.append({
                    "observed_label": observed_label,
                    "suggested_label": LABEL,
                    "observed_tehsil": observed_place,
                    "label_similarity_not_ocr_confidence": round(score, 3),
                    "regional_hint_match": normalized_place in regional,
                    "reference_source": "user-supplied district_tehsil.md",
                    "requires_operator_review": True,
                    "original_ocr_unchanged": True,
                    "tehsil_verified_by_official_authority": False,
                })
                seen.add(key)
            break
    return matches
