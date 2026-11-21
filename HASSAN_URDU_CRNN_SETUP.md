# Fifth OCR candidate: Multi-Font Urdu CRNN, ResNet18 + BiLSTM + CTC

Research comparison only; DOES NOT touch the Windows SecureEntry application.

**Upstream author:** Mohammad Hassan, 2026.
- Public source and exact line architecture: https://github.com/hassan-mhrq/Urdu_OCR_Project_R
- Original trained line checkpoint (about 64.7 MB):
  https://github.com/hassan-mhrq/Urdu_OCR_Project_R/blob/main/checkpoints/model_lines/best_urdu_crnn_lines.pth
- Character vocabulary (145 classes):
  https://github.com/hassan-mhrq/Urdu_OCR_Project_R/blob/main/checkpoints/model_lines/vocab.json
- Upstream source licence MIT. Exact original licence retained under
  `third_party_licenses/HASSAN_URDU_CRNN_MIT.txt`.
- Training dataset MMU-OCR-21 (published as CC BY 4.0). Follow dataset
  attribution and the complete relevant model/license terms for downstream use.

The original author reports **4.13% line CER on their own line-level holdout**,
NOT on Pakistani CNIC addresses. Source claims are not mobile benchmarks or
guarantees that address numbers will be read correctly.

## Why this model

Previous same-device private CNIC line OCR experiments:
1. UTRNet-Large: most readable of the tested options, ~22 s / 320px line.
2. UTRNet-Small: ~2.3 s / line but district and Chak digit errors.
3. PaddleOCR PP-OCRv5: ~0.3-1 s / line but many Nastaliq errors.
4. Indra RTL: ~0.03 s / line but severe words/digit errors.

This fifth **independently trained** ResNet18-BiLSTM-CTC model is trained on
Naskh, Nastaleeq and Tehreer printed Urdu styles. Its actual checkpoint is
public and runnable via PyTorch. Only real test output can establish its
accuracy on the target CNIC.

## Android Termux setup

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only && python -m unittest discover -s tests -v && bash scripts/setup_hassan_urdu_crnn_termux.sh
```

The installer downloads only the original public checkpoint. It does not
upload or read any private images. It installs Termux PyTorch/NumPy/Pillow
packages (which you likely already have).

**Why no torchvision?** The official model depends on torchvision.models
ResNet18, whose prebuilt package can be problematic on Android. The
`hassan_crnn_puretorch.py` preserves exactly the ResNet18 layer1/layer2
registered names, convolution strides, batchnorm, two-layer bidirectional LSTM
and CTC output, so trained weights can load with `strict=True` without
torchvision. Checkpoint loading uses `weights_only=True` for safety.

## Compare all four private line crops

```bash
python hassan_urdu_crnn.py \
 --line outputs/utrnet_line_crops/current_1.png \
 --line outputs/utrnet_line_crops/current_2.png \
 --line outputs/utrnet_line_crops/permanent_1.png \
 --line outputs/utrnet_line_crops/permanent_2.png \
 --threads 2 --show-text
```

Defaults to the original **32x384** image geometry and original greedy CTC
algorithm. No horizontal flip is applied, unlike the UTRNet experiments.
Private OCR text is printed only with `--show-text`, and nothing is saved
or uploaded. REDACT private text before sharing terminal output.

## Production gate

No automatic correction of names, locations, field labels or digits.
Compare every field to the original image; a database may provide
review-only spelling suggestions but must never invent missing address
data. Test many authorized and varied cards, calculate exact line match,
character error rate, and digit accuracy. Do not deploy until validated.
