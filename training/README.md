# Training & Evaluating YOLOv8 / YOLO11 Safety Helmet Models

The FastAPI backend loads trained weights from:

```
backend/models/best.pt
```

> **Honest Status Note:** No labeled dataset or test video is included in this repository, so **no model retraining has been performed here**. Always keep a backup of your current production `backend/models/best.pt` as a rollback option and only replace it after measured improvement on an unseen labeled validation/test set.
>
> Note also that the **local** `backend/models/best.pt` (`Hardhat` / `NO-Hardhat`, hard-hat checkpoint) differs from the **EC2 production** `best.pt` (`With Helmet` / `Without Helmet`). Back up and evaluate the exact EC2 weights separately.

---

## 1. Dataset Curation Checklist (Target: 3,000–5,000 Images)

For reliable real-world accuracy, collect and annotate images covering:

- Workers **wearing helmets** and workers **without helmets** (balanced close to 1:1)
- Different helmet **colors** (white, yellow, blue, red, orange) and **shapes** (industrial hard hats &/or motorcycle helmets depending on deployment domain!)
- Front-facing, side-facing, angled, and partial-head-occlusion poses
- Multiple workers in one frame (crowded scenes)
- Indoor & outdoor lighting, low-light, strong backlight, and shadows
- Different camera resolutions (webcam, CCTV, mobile)
- **Hard negatives**: people wearing ordinary caps, beanies, hoods, or dark thick hair (MUST be labeled `No Helmet`, never `Helmet`!)

Recommended annotation tools: **CVAT** or **Roboflow**. Export in YOLO format with exact classes:
- `0: Helmet`
- `1: No Helmet`

---

## 2. Dataset Preparation & Automated Quality Audit

`prepare_kaggle_dataset.py` now checks exact duplicates (SHA-256), cross-split train/val/test leakage, corrupted/unreadable images, filename collisions, missing labels, and class imbalance, writing `dataset_audit_report.json`:

```powershell
python training/prepare_kaggle_dataset.py --dataset andrewmvd/hard-hat-detection --output-dir dataset/safety-helmet
```

Supported Kaggle presets:
- `andrewmvd/hard-hat-detection` (Pascal VOC XML -> YOLO)
- `snehilsanyal/construction-site-safety-image-dataset-roboflow` (10-class PPE -> 2-class)
- `vodan37/yolo-helmethead` (YOLO 2-class)

---

## 3. Training on Google Colab T4 GPU (YOLOv8 vs YOLO11)

Open [train_yolov8_helmet.ipynb](train_yolov8_helmet.ipynb) in Google Colab (**Runtime -> T4 GPU**). You can train both `yolov8s.pt` (baseline) and `yolo11n.pt` / `yolo11s.pt` (candidate) with realistic augmentation:
- Brightness/exposure & contrast (`hsv_v=0.4`, `hsv_s=0.6`, `hsv_h=0.015`)
- Horizontal flip (`fliplr=0.5`), vertical flip disabled (`flipud=0.0`)
- Moderate rotation (`degrees=10.0`), scale (`scale=0.5`), translate (`translate=0.1`)
- Optional motion blur / brightness-contrast via Albumentations if installed

---

## 4. Evaluating & Calibrating Thresholds (No Guessing)

Evaluate on **unseen** test images or video (`Uncertain` is NEVER counted as confirmed safe `Helmet`):

```powershell
python training/evaluate_model.py `
  --model backend/models/best.pt `
  --data dataset/safety-helmet/data.yaml `
  --split test `
  --run-val `
  --sweep-thresholds `
  --output-json evaluation_report.json
```

Evaluate live track stability / label flicker rate on an unseen video:

```powershell
python training/evaluate_model.py `
  --model backend/models/best.pt `
  --video path/to/unseen_site.mp4 `
  --save-video eval_annotated.mp4 `
  --output-json video_eval_report.json
```

Use the `--sweep-thresholds` output to set `HELMET_MIN_CONFIDENCE`, `NO_HELMET_MIN_CONFIDENCE`, and `UNCERTAIN_MIN_CONFIDENCE` in `backend/.env`.

---

## 5. Benchmarking YOLOv8 vs YOLO11

Compare candidate models on identical unseen data & CPU speed (never overwrites `best.pt`):

```powershell
python training/benchmark_models.py `
  --models backend/models/best.pt path/to/yolo11n_helmet_best.pt path/to/yolo11s_helmet_best.pt `
  --data dataset/safety-helmet/data.yaml `
  --split test `
  --run-val `
  --device cpu `
  --output-md benchmark_report.md
```
