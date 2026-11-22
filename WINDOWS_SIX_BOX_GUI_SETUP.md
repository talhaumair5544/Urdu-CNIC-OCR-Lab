# Windows CNIC Back — Six-step Offline Numbered Multi-Box Crop GUI

This is **only** in the independent `Urdu-CNIC-OCR-Lab`. It does not alter
SecureEntry, PostgreSQL, any executable or the OCR model.

## Exactly six manual selections per source image

1. **Box #1:** Current / موجودہ پتہ — part 1
2. **Box #2:** Current / موجودہ پتہ — part 2
3. **Box #3:** Current / موجودہ پتہ — part 3
4. **Box #4:** Permanent / مستقل پتہ — part 1
5. **Box #5:** Permanent / مستقل پتہ — part 2
6. **Box #6:** Permanent / مستقل پتہ — part 3

Every step is `drag green rectangle → Preview & Save Box → enlarged preview
→ YES Save`. The saved rectangle turns RED with an easy-to-read index.
The next step becomes active only after the operator explicitly saves.

The GUI supports `Clear Selection`, `Undo Last Box`, `New Session`,
`Open Image` and `Finish & Overview`. Finish is unavailable until
exactly 3 CURRENT and 3 PERMANENT crops are saved. Box #1..#6 stay on the
onscreen image while selecting later fields.

## Windows CMD (from already installed independent Lab)

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_multi_box_crop_gui.py" -v && .venv\Scripts\python.exe multi_box_crop_gui.py --image "PATH_TO_LOCAL_BACK_SIDE_IMAGE.jpeg"
```

Replace `PATH_TO_LOCAL_BACK_SIDE_IMAGE.jpeg` with the actual **PRIVATE**
Windows path, quoted as shown. It should be supplied only at the command
line on your own PC, not committed to the GitHub repository.

All six crops and the numbered overview are written under a new, uniquely
named **private session**:

```text
C:\Urdu-CNIC-OCR-Lab\outputs\multi_box_crops\session_YYYYMMDD_HHMMSS_xxxxxx\
  01_current_1.png
  02_current_2.png
  03_current_3.png
  04_permanent_1.png
  05_permanent_2.png
  06_permanent_3.png
  overview_numbered.png
  boxes.json
```

The `overview_numbered.png` is generated after **every** box save and
automatically opened after all 6 are completed. Its six red rectangles
include matching numerical labels 1..6.

`boxes.json` contains image size, bounding-box coordinates, field part
numbers and local crop filenames, NOT the OCR text or a CNIC identifier.

The user can inspect the screenshot of the numbered overview, then report
which region corresponds to which desired OCR label. This phase **does not
automatically OCR, modify, upload, verify, or save a person record**.
All image crops stay in `outputs/` which is Git-ignored.

### Important

The numbered overview contains an actual photo of the back-side CNIC and
potentially private address / ID / QR data. Before sending to chat or to
anyone else, **redact identifiers, QR and unrelated personal information**.
The tool intentionally does not invent or change any captured text.
