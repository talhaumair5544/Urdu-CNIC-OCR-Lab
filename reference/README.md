# OCR contract — independent Urdu CNIC OCR Lab

This is an **independent research project**. It must not modify the SecureEntry Control System, production data, or either EXE.

## Inputs

- Front image (local, private): fixed-field recognition for person name, father name and 13-digit CNIC number.
- Back image (local, private): Urdu address recognition from the address region only.
- The five user-supplied tables under `reference/source/` are public geographic/linguistic **hints**, not authenticated NADRA records. Their source spellings are preserved.
- Never commit any private card image, complete CNIC, address, raw OCR output, or model-training sample containing personal data.

## Outputs and trust levels

1. `front.name_raw`, `front.father_name_raw`, `front.cnic_raw`: values read **from image**. 'Locked' means do not synthesize or replace them from geo reference. Reject invalid CNIC digit lengths and mark unreadable fields for review.
2. `back.address_raw`: full original text recognized from the back image, unchanged by reference matching.
3. `back.address_suggestions`: possible alternatives for uncertain spelling; identify source table and evidence; human verification required.
4. `cnic.registration_region_hint`: first digit; `historical_district_hint`: first three digits if found in the supplied table. **Neither establishes a current or permanent address.** No mismatch is proof that OCR was wrong.
5. If a postal code or Chak suffix matches a reference row, treat that as corroboration only. Do not invent an unobserved village, post office, Chak number, district, or address field.
6. Keep image-based confidence separate from geographic string similarity. Similarity is **not** OCR confidence.

## Existing Phase 1 implementation

- `ocr_cli.py`: Tesseract Urdu/English baseline, compares page segmentation modes. Does not yet locate the address rectangle, perform multi-engine voting, or train a CNIC OCR model.
- `reference_lookup.py`: standard-library, local-only prefix hints and fuzzy review suggestions, reading supplied reference tables. Runs independently; it is **not yet connected to OCR output**.
- `tests/test_reference_lookup.py`: synthetic, non-private checks.

## Try without any private CNIC numbers

```bash
cd ~/Urdu-CNIC-OCR-Lab
python -m unittest discover -s tests -v
python reference_lookup.py --prefix 311 --word "بہاولنکر" --kind district
```

## Roadmap

1. Audit and annotate reference provenance; correct contradictions only with verification and version history.
2. Capture cropped, redacted/authorized CNIC samples and independently evaluate recognizers with character-error-rate (CER), word-error-rate (WER), and exact field accuracy.
3. Add back-side address detection and multiple image-enhancement variants. Keep original image and original OCR output.
4. Suggest spellings with candidate score and context; never silently mutate an address.
5. Optimize a trained or fine-tuned recognizer only after sufficient labeled samples. The reference lexicon alone cannot train a recognizer or guarantee accurate Nastaliq reading.
