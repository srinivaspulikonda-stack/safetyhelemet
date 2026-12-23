# Training the YOLOv8 Safety Helmet Detection Model

The backend expects trained YOLOv8 weights at:

```
backend/models/best.pt
```

## Dataset Requirements

Annotate images with two consistent classes (YOLO `.txt` bounding box format):

- `0`: `Helmet` — worker wearing a safety helmet / hard hat
- `1`: `No Helmet` — worker head visible without a safety helmet

Split your dataset into:

```
dataset/safety-helmet/
├── images/
│   ├── train/   (70–80%)
│   ├── val/     (10–15%)
│   └── test/    (10–15%)
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Good public sources include annotated **Construction Site Safety** / **Hard Hat Workers** datasets from Roboflow Universe or Kaggle (verify licensing and class labels).

## Training Steps (Google Colab)

1. Open [train_yolov8_helmet.ipynb](train_yolov8_helmet.ipynb) in Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run Step 1 to install `ultralytics` and download/unzip your dataset.
4. Confirm `data.yaml` points to the right paths and class names (`Helmet`, `No Helmet`).
5. Train `yolov8s.pt` (or `yolov8n.pt` if you need faster CPU inference on a laptop without a GPU).
6. Evaluate `mAP50`, `mAP50-95`, precision, recall, and the confusion matrix on the validation/test split.
7. Run the final cell to download `best.pt`.
8. Place it into `backend/models/best.pt` and click **Recheck Model** in the web dashboard.

## Automatic Class Mapping

The backend maps common hard-hat dataset labels automatically (for example: `Hardhat` -> `Helmet`, `NO-Hardhat` -> `No Helmet`, `head` -> `No Helmet`). Unrelated classes like `Safety Vest` are safely ignored. You can override mappings in `backend/.env` with `HELMET_CLASS_NAMES` and `NO_HELMET_CLASS_NAMES`.
