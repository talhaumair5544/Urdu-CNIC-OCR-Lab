#!/usr/bin/env python3
"""Build a local SQLite gazetteer from all FIVE pre-existing user-supplied tables.

No Internet, no model installation, no CNIC or personal OCR input. The SOURCE
tables are reference hints, NOT verified government or NADRA data. Database
is generated under ignored outputs/geo/, never committed to GitHub.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from reference_lookup import REGIONS, normalize, rows

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "outputs" / "geo" / "pakistan_geo.sqlite3"
SOURCE_FILES = (
    "district_tehsil.md", "cnic_prefixes.md", "chak_suffixes.md",
    "locality_names.md", "post_offices.md",
)

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE source_files (
  filename TEXT PRIMARY KEY, row_count INTEGER NOT NULL,
  trust_level TEXT NOT NULL DEFAULT 'user_supplied_unverified'
);
CREATE TABLE districts (
  id INTEGER PRIMARY KEY, province TEXT NOT NULL, name TEXT NOT NULL,
  normalized TEXT NOT NULL, tehsil_field_raw TEXT NOT NULL,
  source_file TEXT NOT NULL REFERENCES source_files(filename)
);
CREATE INDEX districts_normalized_idx ON districts(normalized);
CREATE TABLE tehsils (
  id INTEGER PRIMARY KEY, district_id INTEGER NOT NULL REFERENCES districts(id),
  name TEXT NOT NULL, normalized TEXT NOT NULL,
  source_file TEXT NOT NULL REFERENCES source_files(filename),
  UNIQUE(district_id, normalized)
);
CREATE INDEX tehsils_normalized_idx ON tehsils(normalized);
CREATE INDEX tehsils_district_idx ON tehsils(district_id);
CREATE TABLE cnic_region1 (
  code TEXT PRIMARY KEY, historical_registration_region TEXT NOT NULL,
  verified_by_nadra INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE cnic_prefix3 (
  code TEXT PRIMARY KEY, region TEXT NOT NULL,
  code_pattern TEXT NOT NULL, district_label TEXT NOT NULL,
  division_label TEXT NOT NULL,
  source_file TEXT NOT NULL REFERENCES source_files(filename)
);
CREATE TABLE chak_suffixes (
  id INTEGER PRIMARY KEY, name_raw TEXT NOT NULL, english_code TEXT NOT NULL,
  description TEXT NOT NULL, category TEXT NOT NULL,
  areas TEXT NOT NULL, example TEXT NOT NULL,
  source_file TEXT NOT NULL REFERENCES source_files(filename)
);
CREATE TABLE chak_aliases (
  suffix_id INTEGER NOT NULL REFERENCES chak_suffixes(id),
  alias TEXT NOT NULL, normalized TEXT NOT NULL,
  PRIMARY KEY (suffix_id, normalized)
);
CREATE INDEX chak_alias_normalized_idx ON chak_aliases(normalized);
CREATE TABLE localities (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, normalized TEXT NOT NULL,
  english_name TEXT NOT NULL, region TEXT NOT NULL,
  district_label TEXT NOT NULL, cnic_code_hint TEXT NOT NULL,
  notes TEXT NOT NULL,
  source_file TEXT NOT NULL REFERENCES source_files(filename)
);
CREATE INDEX localities_normalized_idx ON localities(normalized);
CREATE TABLE post_office_groups (
  id INTEGER PRIMARY KEY, province TEXT NOT NULL, district_label TEXT NOT NULL,
  gpo_code TEXT NOT NULL, office_list_raw TEXT NOT NULL,
  source_file TEXT NOT NULL REFERENCES source_files(filename)
);
CREATE TABLE post_offices (
  id INTEGER PRIMARY KEY, group_id INTEGER NOT NULL REFERENCES post_office_groups(id),
  name TEXT NOT NULL, normalized TEXT NOT NULL, postal_code TEXT,
  UNIQUE(group_id, normalized, postal_code)
);
CREATE INDEX post_office_normalized_idx ON post_offices(normalized);
CREATE INDEX post_office_group_idx ON post_offices(group_id);
"""


def import_source(conn: sqlite3.Connection) -> dict[str, int]:
    """Import originals without replacing historical labels or guessing missing places."""
    source_counts = {filename: len(rows(filename)) for filename in SOURCE_FILES}
    for filename, count in source_counts.items():
        if count < 1:
            raise ValueError(f"Source table unexpectedly empty: {filename}")
        conn.execute(
            "INSERT INTO source_files(filename,row_count) VALUES (?,?)",
            (filename, count),
        )

    for region_code, region_name in REGIONS.items():
        conn.execute(
            "INSERT INTO cnic_region1 VALUES(?,?,0)",
            (region_code, region_name),
        )

    for serial, province, district, raw_tehsils, *_ in rows("district_tehsil.md"):
        district_id = int(serial)
        conn.execute(
            "INSERT INTO districts VALUES(?,?,?,?,?,?)",
            (district_id, province, district, normalize(district),
             raw_tehsils, "district_tehsil.md"),
        )
        # ICT table explicitly says it has no separate tehsil: do not fabricate one.
        if "کوئی الگ تحصیل نہیں" in raw_tehsils:
            continue
        for tehsil in raw_tehsils.split("،"):
            tehsil = " ".join(tehsil.split())
            if tehsil:
                conn.execute(
                    "INSERT OR IGNORE INTO tehsils(district_id,name,normalized,source_file) "
                    "VALUES (?,?,?,?)",
                    (district_id, tehsil, normalize(tehsil), "district_tehsil.md"),
                )

    for region, prefix, pattern, district, division, *_ in rows("cnic_prefixes.md"):
        if not re.fullmatch(r"[0-9]{3}", prefix):
            raise ValueError(f"Bad 3 digit prefix: {prefix}")
        conn.execute(
            "INSERT INTO cnic_prefix3 VALUES (?,?,?,?,?,?)",
            (prefix, region, pattern, district, division, "cnic_prefixes.md"),
        )

    for serial, raw, english, meaning, category, areas, example, *_ in rows("chak_suffixes.md"):
        sid = int(serial)
        conn.execute(
            "INSERT INTO chak_suffixes VALUES(?,?,?,?,?,?,?,?)",
            (sid, raw, english, meaning, category, areas, example, "chak_suffixes.md"),
        )
        for part in raw.split("/"):
            alias = " ".join(part.split())
            if alias:
                conn.execute(
                    "INSERT OR IGNORE INTO chak_aliases VALUES (?,?,?)",
                    (sid, alias, normalize(alias)),
                )

    for serial, name, english, region, district, code_hint, notes, *_ in rows("locality_names.md"):
        conn.execute(
            "INSERT INTO localities(id,name,normalized,english_name,region,district_label,cnic_code_hint,notes,source_file) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (int(serial), name, normalize(name), english, region, district,
             code_hint, notes, "locality_names.md"),
        )

    for serial, province, district, gpo, office_raw, *_ in rows("post_offices.md"):
        group_id = int(serial)
        conn.execute(
            "INSERT INTO post_office_groups VALUES (?,?,?,?,?,?)",
            (group_id, province, district, gpo, office_raw, "post_offices.md"),
        )
        for name_raw in office_raw.split("،"):
            name_raw = " ".join(name_raw.strip().split())
            if not name_raw:
                continue
            match = re.search(r"\(\s*([0-9]{5})\s*\)", name_raw)
            postal_code = match.group(1) if match else None
            # Only strip an explicit 5-digit postal-code annotation.
            name = re.sub(r"\(\s*[0-9]{5}\s*\)", "", name_raw).strip()
            if name:
                conn.execute(
                    "INSERT OR IGNORE INTO post_offices"
                    "(group_id,name,normalized,postal_code) VALUES(?,?,?,?)",
                    (group_id, name, normalize(name), postal_code),
                )
    return source_counts


def build_database(path: Path = DEFAULT_DB) -> dict[str, int]:
    """Atomically replace generated DB; NEVER use existing production databases."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        prefix=".geo_build_", suffix=".sqlite3", dir=path.parent, delete=False
    )
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        with closing(sqlite3.connect(tmp_path)) as conn:
            conn.executescript(SCHEMA)
            with conn:
                import_source(conn)
            stats = db_stats(conn)
        os.replace(tmp_path, path)
        return stats
    finally:
        tmp_path.unlink(missing_ok=True)


def db_stats(conn: sqlite3.Connection) -> dict[str, int]:
    names = (
        "source_files", "districts", "tehsils", "cnic_region1", "cnic_prefix3",
        "chak_suffixes", "chak_aliases", "localities",
        "post_office_groups", "post_offices",
    )
    return {
        name: conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        for name in names
    }


def get_stats(path: Path = DEFAULT_DB) -> dict[str, int]:
    if not Path(path).is_file():
        raise FileNotFoundError("Geo SQLite not built; run python geo_sqlite.py init")
    with closing(sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)) as conn:
        return db_stats(conn)


def main():
    p = argparse.ArgumentParser(description="Offline local-only geo reference SQLite")
    p.add_argument("action", choices=("init", "stats"), help="Build DB or inspect counts")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = p.parse_args()
    if args.action == "init":
        stats = build_database(args.db)
        print("OFFLINE SQLITE BUILT:", args.db.resolve())
    else:
        stats = get_stats(args.db)
        print("OFFLINE SQLITE:", args.db.resolve())
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("DATA TRUST: user-supplied, UNVERIFIED; not NADRA/government authority.")
    print("NO CNIC or private OCR stored; SQLite is local-only.")


if __name__ == "__main__":
    main()
