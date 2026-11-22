# Windows: Finish manual review of Chak numbers (offline)

The user has ALREADY completed the six-box session and targeted digit
cropping on Windows. This is not another OCR enhancement or new crop.
The last measured offline PaddleOCR readings were:

- Box 3: `174` for original, grayscale and black/white passes.
- Box 6: `Pu174`, `Put174`, `Pu174` (NO fully numeric OCR outputs).
- A possible `174` substring is present in Box 6, but the **full OCR is
  noisy**. This is NOT proof of printed digits. Previous visual screenshots
  appeared to show `174` in both addresses, but human card inspection
  is required; do not silently strip the letters.

## Update + launch local human-verification GUI

Run Windows CMD:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_six_box_digit_approve.py" -v && .venv\Scripts\python.exe six_box_digit_approve.py --latest --threads 4
```

What it does:
1. Finds the latest COMPLETE saved 6-box GUI session and complete pair
   of numeric crops (no new digit crop or OCR model download).
2. Uses the already installed English PaddleOCR ONNX to obtain **display-only
   OCR hints**, with raw/noisy OCR and numeric substring clearly labeled.
3. Opens the original saved address line for Box **3 (current)** alongside
   its enlarged number crop. **Independently** inspect the printed digits,
   enter them manually, then re-enter a second time. Tick the image checked
   box only after looking at the original text line. Click Confirm/Next.
4. Repeats separately for Box **6 (permanent)**. The two values can be
   legitimately different. No number is copied between addresses.
5. A FINAL confirmation dialog displays both manually entered numbers.
   Only if you explicitly approve this final local save, a new private JSON
   record appears under the same ignored session:

```text
outputs\multi_box_crops\session_...\manual_digit_reviews\verified_...json
```

The JSON contains only the two operator-typed Chak digit strings and
verification flags; it does not store the raw OCR text, photograph, CNIC
number, names or full address. No file is saved on cancel, mismatch or
missing image-verification approval. No automatic production changes,
cloud OCR calls, or upload to GitHub; SecureEntry remains untouched.

The GUI saves a record of **what the operator explicitly verified from the
picture**, not a claim that a government registry validates those values.
When you are satisfied with both numeric fields we can proceed to benchmark
front-side English Name, Father Name and 13-digit number separately.
