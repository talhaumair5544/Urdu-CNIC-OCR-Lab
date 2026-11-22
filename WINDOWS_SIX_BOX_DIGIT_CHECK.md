# Windows: recheck Chak digits from SIX already-saved address boxes

Your saved six-box session is already complete. Its mapping stays:
- 1: Current address heading
- 2: Current first text line
- **3: Current second text line WITH Chak number**
- 4: Permanent heading
- 5: Permanent first text line
- **6: Permanent second text line WITH Chak number**

A previous Windows run read the numeric tokens differently across Box 3 and
Box 6 with UTRNet-Small official. A separate PP-OCRv5 English recognition
on ONLY the digits from each relevant image is a worthwhile test; neither
model is proof of the printed value.

## One CMD command

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_six_box_digit_verify.py" -v && .venv\Scripts\python.exe six_box_digit_verify.py --latest --threads 4 --show-digits
```

The script reads `boxes.json` from the latest COMPLETE local six-box session.
There is **no need to redraw six boxes**, recapture or upload the full card.

It opens a local visual GUI showing **Box 3**:
1. Mouse-drag tightly around ONLY Chak number digits, excluding Urdu label,
   surname, date, QR, ID or surrounding background.
2. Click **Preview & Save Digits**. Inspect enlarged preview; choose YES only
   if the digits are complete and no adjacent word is included.
3. The GUI switches automatically to **Box 6**. Repeat.
4. After the second crop is confirmed, the GUI closes and a **single
   offline PP-OCRv5 English ONNX session** reads both cropped numeric regions.

Output contains an independently recognized number for CURRENT and
PERMANENT, their inference times, and a comparison status.

- `SAME_OCR_NOT_PROOF_OF_SAME_ADDRESS`: OCR strings match, not verified.
- `DIFFERENT_OCR_NOT_PROOF_OF_ERROR`: OCR strings differ; this might reflect
   legitimate different addresses or recognition errors.
- `INCOMPLETE_OR_AMBIGUOUS_OCR_MANUAL_REVIEW`: one OCR result is not
   a clean 1..6 digit token.

**No numeric result is automatically approved, replaced or saved in
SecureEntry.** The original image must be manually checked for each
address independently. Geography is never evidence to change digits.

Output crops are saved only locally within the selected private session:

```text
C:\Urdu-CNIC-OCR-Lab\outputs\multi_box_crops\session_...\digit_checks\check_...\
  current.png
  permanent.png
```

Each run gets a unique new check directory, preventing accidental reuse
of older number crops. `outputs/` is git-ignored. No OCR service or network
request is made after the code pull. Omitting `--show-digits` keeps numeric
values out of console output.

Additional fix in the same update: geo label parsing recognizes duplicated
Urdu OCR spelling variants of `بستی` (such as `بسستی` and `ببستی`).
It only identifies the field for *suggestion/review*; it never changes
the raw OCR or inserts a missing locality into the reference dictionary.
