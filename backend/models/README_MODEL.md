# YOLOv8 Trained Model Directory

Place your trained safety helmet detection model weights in this folder as:

```
backend/models/best.pt
```

## Expected Classes

The backend automatically normalizes and maps common safety helmet dataset class names:

- **Helmet (Green box)**: `helmet`, `hardhat`, `hard_hat`, `with_helmet`, `safety_helmet`
- **No Helmet (Red box)**: `no_helmet`, `without_helmet`, `no_hardhat`, `no_hard_hat`, `head`, `without_safety_helmet`

If your trained dataset uses different class names, configure `HELMET_CLASS_NAMES` and `NO_HELMET_CLASS_NAMES` in `backend/.env` (comma-separated).

## How to Train `best.pt`

See the Google Colab notebook and instructions in `../../training/train_yolov8_helmet.ipynb` and `../../training/README.md`.

## Important

Do **not** place a generic COCO `yolov8n.pt` file here—COCO does not contain `Helmet` / `No Helmet` classes. The application intentionally stays in "Model Not Configured" mode until valid trained safety helmet weights (`best.pt`) are added.
