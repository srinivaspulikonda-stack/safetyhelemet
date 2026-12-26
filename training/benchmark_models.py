"""Side-by-side benchmark for YOLOv8 vs YOLO11 (or any trained YOLO .pt weights).

Never downloads weights automatically, never fabricates metrics, and NEVER replaces
backend/models/best.pt.

Example:
  python training/benchmark_models.py ^
    --models backend/models/best.pt path/to/yolo11n_helmet_best.pt path/to/yolo11s_helmet_best.pt ^
    --data dataset/safety-helmet/data.yaml ^
    --split test ^
    --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.constants import LABEL_HELMET, LABEL_NO_HELMET
from app.services.detector import RawDetection, map_class_names
from evaluate_model import _resolve_split_dirs, evaluate_predictions, load_yolo_ground_truth

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def benchmark_single_model(
    model_path: Path,
    *,
    image_files: List[Path],
    labels_dir: Path | None,
    gt_cls_map: Dict[int, str],
    data_yaml: Path | None,
    split: str,
    imgsz: int,
    device: str,
    raw_conf: float,
    iou: float,
    helmet_min_conf: float,
    no_helmet_min_conf: float,
    uncertain_min_conf: float,
    run_val: bool,
) -> Dict:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    raw_names = {int(k): str(v) for k, v in (model.names or {}).items()}
    cls_map, _mh, _mnh, _un = map_class_names(raw_names)
    params = sum(p.numel() for p in model.model.parameters())

    entry: Dict = {
        "model": model_path.name,
        "path": str(model_path),
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "parameters": params,
        "classes": raw_names,
    }

    if image_files:
        warm = cv2.imread(str(image_files[0]))
        if warm is not None:
            model.predict(source=warm, conf=raw_conf, imgsz=imgsz, device=device, verbose=False)

        latencies: List[float] = []
        records: List[Dict] = []
        for img_path in image_files:
            frame = cv2.imread(str(img_path))
            if frame is None or frame.size == 0:
                continue
            h, w = frame.shape[:2]
            t0 = time.perf_counter()
            res = model.predict(
                source=frame,
                conf=raw_conf,
                iou=iou,
                imgsz=imgsz,
                agnostic_nms=False,
                device=device,
                verbose=False,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)

            preds: List[RawDetection] = []
            if res and getattr(res[0], "boxes", None) is not None and len(res[0].boxes) > 0:
                boxes = res[0].boxes
                for coords, cf, cid in zip(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy().astype(int),
                ):
                    canonical = cls_map.get(int(cid))
                    if canonical is None:
                        continue
                    preds.append(
                        RawDetection(
                            label=canonical,
                            raw_class=str(model.names[int(cid)]),
                            raw_label=canonical,
                            confidence=round(float(cf), 4),
                            x1=float(coords[0]),
                            y1=float(coords[1]),
                            x2=float(coords[2]),
                            y2=float(coords[3]),
                        )
                    )
            gt = load_yolo_ground_truth(labels_dir / f"{img_path.stem}.txt", w, h, gt_cls_map) if labels_dir else []
            records.append({"image": img_path.name, "gt": gt, "raw_preds": preds})

        avg_ms = float(np.mean(latencies)) if latencies else 0.0
        entry["avg_latency_ms"] = round(avg_ms, 2)
        entry["p95_latency_ms"] = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0
        entry["cpu_fps" if device == "cpu" else "fps"] = round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0

        if labels_dir is not None and labels_dir.is_dir():
            ev = evaluate_predictions(
                records,
                helmet_min_conf=helmet_min_conf,
                no_helmet_min_conf=no_helmet_min_conf,
                uncertain_min_conf=uncertain_min_conf,
                max_cases=0,
            )
            entry["helmet_precision"] = ev["per_class"][LABEL_HELMET]["precision"]
            entry["helmet_recall"] = ev["per_class"][LABEL_HELMET]["recall"]
            entry["no_helmet_precision"] = ev["per_class"][LABEL_NO_HELMET]["precision"]
            entry["no_helmet_recall"] = ev["per_class"][LABEL_NO_HELMET]["recall"]
            entry["helmet_fp_rate"] = ev["per_class"][LABEL_HELMET]["fp_rate"]
            entry["helmet_fn_rate"] = ev["per_class"][LABEL_HELMET]["fn_rate"]
            entry["no_helmet_fp_rate"] = ev["per_class"][LABEL_NO_HELMET]["fp_rate"]
            entry["no_helmet_fn_rate"] = ev["per_class"][LABEL_NO_HELMET]["fn_rate"]
            entry["critical_no_helmet_as_helmet"] = ev["critical_no_helmet_predicted_as_helmet"]

    if run_val and data_yaml is not None and data_yaml.is_file():
        val_res = model.val(data=str(data_yaml), split=split, imgsz=imgsz, device=device)
        entry["precision"] = round(float(val_res.box.mp), 4)
        entry["recall"] = round(float(val_res.box.mr), 4)
        entry["mAP50"] = round(float(val_res.box.map50), 4)
        entry["mAP50_95"] = round(float(val_res.box.map), 4)

    return entry


def to_markdown(rows: List[Dict]) -> str:
    headers = [
        "Model",
        "Size (MB)",
        "Params",
        "Avg Latency (ms)",
        "mAP50",
        "mAP50-95",
        "Helmet P/R",
        "No-Helmet P/R",
        "Crit NH→H",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        hp = f"{r['helmet_precision']}/{r['helmet_recall']}" if "helmet_precision" in r else "N/A"
        nhp = f"{r['no_helmet_precision']}/{r['no_helmet_recall']}" if "no_helmet_precision" in r else "N/A"
        lines.append(
            f"| {r['model']} | {r['size_mb']} | {r['parameters']:,} | {r.get('avg_latency_ms', 'N/A')} | "
            f"{r.get('mAP50', 'N/A')} | {r.get('mAP50_95', 'N/A')} | {hp} | {nhp} | "
            f"{r.get('critical_no_helmet_as_helmet', 'N/A')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark multiple YOLO models (e.g. YOLOv8 vs YOLO11).")
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--raw-conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--helmet-min-conf", type=float, default=0.55)
    parser.add_argument("--no-helmet-min-conf", type=float, default=0.40)
    parser.add_argument("--uncertain-min-conf", type=float, default=0.28)
    parser.add_argument("--run-val", action="store_true")
    parser.add_argument("--output-json", type=Path, default=Path("benchmark_report.json"))
    parser.add_argument("--output-md", type=Path, default=Path("benchmark_report.md"))
    args = parser.parse_args()

    images_dir = args.images
    labels_dir = args.labels
    gt_cls_map: Dict[int, str] = {}
    if args.data is not None:
        images_dir, labels_dir, gt_cls_map = _resolve_split_dirs(args.data, args.split)

    image_files: List[Path] = []
    if images_dir is not None and images_dir.is_dir():
        image_files = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    results: List[Dict] = []
    for mp in args.models:
        if not mp.is_file():
            print(f"Skipping missing model: {mp}", file=sys.stderr)
            continue
        results.append(
            benchmark_single_model(
                mp,
                image_files=image_files,
                labels_dir=labels_dir,
                gt_cls_map=gt_cls_map,
                data_yaml=args.data,
                split=args.split,
                imgsz=args.imgsz,
                device=args.device,
                raw_conf=args.raw_conf,
                iou=args.iou,
                helmet_min_conf=args.helmet_min_conf,
                no_helmet_min_conf=args.no_helmet_min_conf,
                uncertain_min_conf=args.uncertain_min_conf,
                run_val=args.run_val,
            )
        )

    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md = to_markdown(results)
    args.output_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
