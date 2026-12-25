# Training YOLOv8 on a Kaggle Safety Helmet Dataset

The FastAPI backend loads trained weights from:

```
backend/models/best.pt
```

Currently, `backend/models/best.pt` uses pretrained YOLOv8n hard-hat weights (`keremberke/yolov8n-hard-hat-detection`, classes `Hardhat` / `NO-Hardhat`). To train and swap in your own **Kaggle-trained** model, follow the steps below.

---

## Supported Kaggle Datasets

| Dataset Slug | Raw Format | Raw Classes | Mapped Classes |
| --- | --- | --- | --- |
| `andrewmvd/hard-hat-detection` *(recommended)* | Pascal VOC XML (~5,000 images) | `helmet`, `head`, `person` | `0: Helmet`, `1: No Helmet` *(drops `person`)* |
| `snehilsanyal/construction-site-safety-image-dataset-roboflow` | YOLO `.txt` (10 PPE classes) | `Hardhat`, `NO-Hardhat`, +8 others | `0: Helmet`, `1: No Helmet` *(drops others)* |
| `vodan37/yolo-helmethead` | YOLO `.txt` (2 classes) | `0: head`, `1: helmet` | `0: Helmet`, `1: No Helmet` |

---

## Option A — Train on Google Colab T4 GPU (Recommended)

1. Open [train_yolov8_helmet.ipynb](train_yolov8_helmet.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Pick your `KAGGLE_DATASET` slug in Step 1 (`andrewmvd/hard-hat-detection` by default).
4. Run all cells — Step 2 automatically downloads from Kaggle via `kagglehub`, converts Pascal VOC XML / remaps YOLO classes into `0: Helmet` and `1: No Helmet`, creates the `80/10/10` train/val/test split, and writes `data.yaml`.
5. Wait for training & evaluation (`VAL mAP50` and `TEST mAP50`), then download `best.pt` from Step 6.
6. Replace **`backend/models/best.pt`** with your downloaded `best.pt` and click **Recheck Model** on http://localhost:5173/ (no backend restart needed — the detector hot-reloads on file change).

---

## Option B — Prepare the Kaggle Dataset Locally

Use [prepare_kaggle_dataset.py](prepare_kaggle_dataset.py) to convert and split any supported Kaggle dataset locally:

```powershell
# Download via kagglehub + convert
pip install kagglehub
python training/prepare_kaggle_dataset.py --dataset andrewmvd/hard-hat-detection --output-dir dataset/safety-helmet

# Or convert a manually downloaded & extracted Kaggle ZIP folder
python training/prepare_kaggle_dataset.py --dataset andrewmvd/hard-hat-detection --input-dir C:\path\to\extracted --output-dir dataset/safety-helmet
```

This creates:

```
dataset/safety-helmet/
├── images/{train,val,test}/
├── labels/{train,val,test}/
└── data.yaml
```

*(Note: Full training on CPU is very slow; use Google Colab's free T4 GPU to train `best.pt` in ~15–25 minutes.)*
