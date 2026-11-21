#!/usr/bin/env python3
"""User-supplied historic 5-digit CNIC registration-zone LOOKUP ONLY.

Never infers, overwrites, or confirms a person's present/permanent address.
No full CNIC is accepted or stored. Data are not official NADRA records.
"""
import argparse
import json
import re
from reference_lookup import normalize, prefix_hint, rows


def hint_for_prefix5(prefix5: str) -> dict:
    if not re.fullmatch(r"[0-9]{5}", prefix5):
        raise ValueError("Exactly five test digits required. Do not provide a complete CNIC.")
    district = prefix_hint(prefix5[:3])
    locality_matches = []
    for row in rows("locality_names.md"):
        if len(row) >= 6 and row[5].strip() == prefix5:
            locality_matches.append({
                "place_name": row[1],
                "district_as_supplied": row[4],
                "reference_code": row[5],
                "source": "user-supplied locality_names.md",
                "verified_by_nadra": False,
            })

    district_tehsils = []
    district_hint = district.get("historical_district_hint")
    if district_hint:
        # Supplied 3-digit tables sometimes group newer districts. Do not split
        # or infer an exact district where the source has a group.
        lookup = normalize(district_hint["district_label"].split("(")[0].strip())
        for row in rows("district_tehsil.md"):
            if len(row) >= 4 and normalize(row[2]) == lookup:
                district_tehsils = [
                    x.strip() for x in row[3].split("،") if x.strip()
                ]
                break

    return {
        "prefix5": prefix5,
        "registration_region_hint": district["registration_region_hint"],
        "historical_district_hint": district_hint,
        "supplied_locality_candidates": locality_matches,
        "tehsil_vocabulary_in_supplied_district": district_tehsils,
        "evidence_type": "user_supplied_registration_reference",
        "verified_by_nadra": False,
        "is_home_address": False,
        "is_address_read_from_image": False,
        "must_not_overwrite_ocr_text": True,
        "only_prioritize_vocabulary_unless_image_confirms": True,
    }


def main():
    parser = argparse.ArgumentParser(description="Offline prefix5 reference hints, not address proof")
    parser.add_argument("--prefix5", required=True, help="Only five digits, not a full CNIC")
    args = parser.parse_args()
    try:
        hint = hint_for_prefix5(args.prefix5)
    except ValueError as err:
        parser.error(str(err))
    print(json.dumps(hint, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
