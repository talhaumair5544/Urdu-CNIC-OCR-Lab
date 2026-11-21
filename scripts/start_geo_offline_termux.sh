#!/data/data/com.termux/files/usr/bin/bash
# Start independent offline geo-aware Urdu CNIC OCR address review.
# No SQL server, packages, network, camera access or GitHub upload needed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python - <<'PY'
import sqlite3
print("Local SQLite bundled with Python:", sqlite3.sqlite_version)
PY
python geo_sqlite.py init
python -m unittest discover -s tests -p 'test_geo*.py' -v
echo
echo "=== DEMO: synthetic OCR line, no private card ==="
python geo_scan.py --demo
echo
echo "=== READY ==="
echo "Review one OCR word: python geo_match.py --kind district --word 'بماولنگر'"
echo "Review pasted OCR text: python geo_scan.py --stdin"
echo "Interactive visual field review (NO SAVE): python geo_review.py"
echo "Explicit approved local-only save: python geo_review.py --save"
echo "Data path (offline): outputs/geo/pakistan_geo.sqlite3"
echo "Do NOT push CNIC photos, personal OCR text or review files to GitHub."
