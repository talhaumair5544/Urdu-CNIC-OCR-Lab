#!/usr/bin/env python3
"""Offline, review-only cross-line context for current/permanent CNIC addresses.

Never rewrites a digit or fills missing address fields from another address.
Current and permanent addresses may legitimately differ; mismatch alerts are
NOT assertions that either OCR reading is false. Geodata is user-supplied,
possibly outdated and unverified. No private files are written or uploaded.
"""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import re
import sqlite3

from geo_sqlite import DEFAULT_DB
from reference_lookup import normalize


def address_group(path: Path) -> str | None:
    # Group ONLY confidently named, sequential crops. Unknown names not guessed.
    found = re.fullmatch(
        r"(current|permanent)(?:[_-][0-9]+)?", Path(path).stem.lower()
    )
    return found.group(1) if found else None


def _best_candidate(reports: list[dict], kind: str, threshold: float) -> str | None:
    proposals = []
    for report in reports:
        for entry in report.get("detected_observations", []):
            if entry.get("field") == kind:
                for option in entry.get("review_candidates", []):
                    score = option["similarity_not_ocr_confidence"]
                    if score >= threshold:
                        proposals.append((score, option["candidate"]))
    if not proposals:
        return None
    proposals.sort(key=lambda t: (-t[0], t[1]))
    return proposals[0][1]


def _known_relationship(db: Path, district: str | None, subplace: str | None,
                        kind: str) -> str:
    if not district or not subplace:
        return "insufficient_reference_evidence"
    if kind == "tehsil":
        query = (
            "SELECT 1 FROM tehsils t JOIN districts d ON d.id=t.district_id "
            "WHERE d.normalized=? AND t.normalized=? LIMIT 1"
        )
    elif kind == "post_office":
        query = (
            "SELECT 1 FROM post_offices p JOIN post_office_groups g ON g.id=p.group_id "
            "WHERE p.normalized=? AND g.district_label=? LIMIT 1"
        )
    else:
        raise ValueError("Unknown relationship type")
    with closing(sqlite3.connect(f"file:{Path(db).resolve()}?mode=ro", uri=True)) as conn:
        if kind == "tehsil":
            matched = conn.execute(query, (normalize(district), normalize(subplace))).fetchone()
        else:
            # Group names can carry extra spaces; SQLite comparisons normalize via Python.
            rows = conn.execute(
                "SELECT DISTINCT g.district_label FROM post_offices p "
                "JOIN post_office_groups g ON g.id=p.group_id WHERE p.normalized=?",
                (normalize(subplace),),
            ).fetchall()
            matched = any(normalize(row[0]) == normalize(district) for row in rows)
    return (
        "supported_by_user_supplied_reference_only"
        if matched else "not_established_by_supplied_reference"
    )


def compare_named_addresses(paths: list[Path], reports: list[dict],
                            db: Path = DEFAULT_DB) -> dict:
    if len(paths) != len(reports):
        raise ValueError("Path/report count mismatch")
    grouped = {"current": [], "permanent": []}
    for path, report in zip(paths, reports):
        label = address_group(path)
        if label:
            grouped[label].append(report)
    summary = {}
    for label, entries in grouped.items():
        number_values = sorted({
            item["observed_ocr"] for report in entries
            for item in report.get("detected_observations", [])
            if item.get("field") == "chak_number"
        })
        district = _best_candidate(entries, "district", 0.78)
        tehsil = _best_candidate(entries, "tehsil", 0.85)
        post_office = _best_candidate(entries, "post_office", 0.85)
        summary[label] = {
            "line_count": len(entries),
            "observed_chak_numbers_private": number_values,
            "distinct_numeric_values": len(number_values),
            "district_tehsil_candidate_relationship":
                _known_relationship(db, district, tehsil, "tehsil"),
            "district_post_office_candidate_relationship":
                _known_relationship(db, district, post_office, "post_office"),
            "all_candidates_unverified": True,
            "operator_must_verify_image": True,
        }
    current = summary["current"]["observed_chak_numbers_private"]
    permanent = summary["permanent"]["observed_chak_numbers_private"]
    comparable = bool(current and permanent)
    return {
        "groups": summary,
        "compared_distinct_address_types": comparable,
        "different_numeric_ocr_values": (set(current) != set(permanent)) if comparable else None,
        "warning_only_not_proof_of_ocr_error": True,
        "may_be_legitimately_different_addresses": True,
        "never_copy_numeric_or_address_from_other_group": True,
    }


def print_review(report: dict, show_text: bool = False, output=print) -> None:
    for label in ("current", "permanent"):
        item = report["groups"][label]
        output(
            f"[GEO CROSS] {label}: {item['line_count']} line(s), "
            f"{item['distinct_numeric_values']} unique OCR Chak numeric value(s)"
        )
        if show_text and item["observed_chak_numbers_private"]:
            output("  PRIVATE OCR Chak numbers (NOT verified):",
                   item["observed_chak_numbers_private"])
        for key in (
            "district_tehsil_candidate_relationship",
            "district_post_office_candidate_relationship",
        ):
            output(f"  {key}: {item[key]}")
    if not report["compared_distinct_address_types"]:
        output("CROSS-ADDRESS NUMERIC CHECK: not comparable (missing numeric evidence).")
    elif report["different_numeric_ocr_values"]:
        output("CAUTION: different OCR Chak number values in CURRENT vs PERMANENT.")
        output("Different addresses can be legitimate. Verify EACH against its OWN image.")
    else:
        output("Current/permanent numeric OCR agrees; agreement is NOT image verification.")
    output("No automatic digit changes, no copying addresses, no approval or save.")


__all__ = ["address_group", "compare_named_addresses", "print_review"]
