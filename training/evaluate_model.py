"""Standalone SAFETRONIX model evaluation script for unseen images and videos.

Evaluates any YOLO .pt weights file without modifying backend/models/best.pt.
Computes REAL measured metrics:
  - Per-class Precision, Recall, F1 score (Helmet, No Helmet)
  - Confusion matrix including 'Uncertain' and 'Background/Missed'
    (Uncertain detections are NEVER counted as confirmed safe Helmet predictions.)
  - False-positive and false-negative case records (with bounding boxes & confidences)
  - CPU/GPU inference latency (avg, p50, p95 ms) and throughput FPS
  - Model file size and parameter count
  - Optional Ultralytics val() mAP50 and mAP50-95 when --data <data.yaml> is supplied
  - Optional --sweep-thresholds to calibrate helmet_min_confidence & no_helmet_min_confidence
  - Optional --video <path> evaluation for track stability & label flicker rate

Usage examples:
  python training/evaluate_model.py --model backend/models/best.pt --images path/to/images --labels path/to/labels
  python training/evaluate_model.py --model backend/models/best.pt --data dataset/safety-helmet/data.yaml --split test
  python training/evaluate_model.py --model backend/models/best.pt --video path/to/test.mp4 --save-video eval_out.mp4
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.constants import LABEL_HELMET, LABEL_NO_HELMET, LABEL_UNCERTAIN
from app.services.detector import (
    ByteTrackLite,
    RawDetection,
    compute_iou,
    draw_detections,
    fuse_ensemble_detections,
    map_class_names,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class BoxItem:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def load_yolo_ground_truth(
    label_path: Path,
    img_w: int,
    img_h: int,
    gt_class_map: Dict[int, str],
) -> List[BoxItem]:
    if not label_path.is_file():
        return []
    items: List[BoxItem] = []
    for raw_line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = (float(p) for p in parts[1:5])
        except ValueError:
            continue
        canonical = gt_class_map.get(cls_id)
        if canonical is None:
            continue
        x1 = max(0.0, (xc - bw * 0.5) * img_w)
        y1 = max(0.0, (yc - bh * 0.5) * img_h)
        x2 = min(float(img_w), (xc + bw * 0.5) * img_w)
        y2 = min(float(img_h), (yc + bh * 0.5) * img_h)
        if x2 <= x1 or y2 <= y1:
            continue
        items.append(BoxItem(label=canonical, confidence=1.0, x1=x1, y1=y1, x2=x2, y2=y2))
    return items


def _resolve_split_dirs(data_yaml: Path, split: str) -> Tuple[Path, Path, Dict[int, str]]:
    import yaml

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(cfg.get("path", data_yaml.parent))
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    rel_img = cfg.get(split) or f"images/{split}"
    images_dir = Path(rel_img)
    if not images_dir.is_absolute():
        images_dir = (base / images_dir).resolve()

    parts = list(images_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        labels_dir = Path(*parts)
    else:
        labels_dir = images_dir.parent / "labels" / images_dir.name

    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        names_dict = {i: str(v) for i, v in enumerate(raw_names)}
    else:
        names_dict = {int(k): str(v) for k, v in raw_names.items()}
    cls_map, _mh, _mnh, _un = map_class_names(names_dict)
    return images_dir, labels_dir, cls_map


def evaluate_predictions(
    image_records: List[Dict],
    *,
    match_iou: float = 0.50,
    helmet_min_conf: float = 0.55,
    no_helmet_min_conf: float = 0.40,
    uncertain_min_conf: float = 0.28,
    conflict_margin: float = 0.15,
    max_cases: int = 50,
) -> Dict:
    """Compute exact 3-state confusion matrix, P/R/F1, and FP/FN cases.

    Uncertain predictions are placed in their own column and NEVER counted as True Positives
    for Helmet compliance.
    """
    classes = [LABEL_HELMET, LABEL_NO_HELMET]
    pred_cols = [LABEL_HELMET, LABEL_NO_HELMET, LABEL_UNCERTAIN, "Missed"]
    matrix: Dict[str, Dict[str, int]] = {
        gt: {pc: 0 for pc in pred_cols} for gt in classes
    }
    matrix["Background"] = {pc: 0 for pc in pred_cols}

    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}
    uncertain_on_gt = {c: 0 for c in classes}
    uncertain_on_bg = 0
    fp_cases: List[Dict] = []
    fn_cases: List[Dict] = []

    for rec in image_records:
        img_name = rec["image"]
        gt_boxes: List[BoxItem] = rec["gt"]
        raw_preds: List[RawDetection] = rec["raw_preds"]

        # Apply exact production 3-state classification pipeline
        classified = fuse_ensemble_detections(
            raw_preds,
            [],
            iou_threshold=0.40,
            helmet_min_conf=helmet_min_conf,
            no_helmet_min_conf=no_helmet_min_conf,
            uncertain_min_conf=uncertain_min_conf,
            conflict_margin=conflict_margin,
        )

        # Match GT to predictions by highest IoU (class-agnostic matching exposes class confusion!)
        pairs: List[Tuple[float, int, int]] = []
        for gi, g in enumerate(gt_boxes):
            gbox = (g.x1, g.y1, g.x2, g.y2)
            for pi, p in enumerate(classified):
                score = compute_iou(gbox, (p.x1, p.y1, p.x2, p.y2))
                if score >= match_iou:
                    pairs.append((score, gi, pi))
        pairs.sort(key=lambda t: t[0], reverse=True)

        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        for score, gi, pi in pairs:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            g = gt_boxes[gi]
            p = classified[pi]
            matrix[g.label][p.label] += 1

            if p.label == g.label:
                tp[g.label] += 1
            elif p.label == LABEL_UNCERTAIN:
                # Uncertain is NOT a safe TP — track separately and count toward FN of confirmed class
                uncertain_on_gt[g.label] += 1
                fn[g.label] += 1
            else:
                # Critical misclass (e.g., No Helmet predicted as Helmet!)
                fp[p.label] += 1
                fn[g.label] += 1
                if len(fp_cases) < max_cases:
                    fp_cases.append({
                        "image": img_name,
                        "type": "class_confusion",
                        "true_label": g.label,
                        "predicted_label": p.label,
                        "confidence": p.confidence,
                        "iou": round(score, 3),
                        "box": [round(p.x1, 1), round(p.y1, 1), round(p.x2, 1), round(p.y2, 1)],
                    })

        # Unmatched ground truth -> Missed (FN)
        for gi, g in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            matrix[g.label]["Missed"] += 1
            fn[g.label] += 1
            if len(fn_cases) < max_cases:
                fn_cases.append({
                    "image": img_name,
                    "type": "missed_object",
                    "true_label": g.label,
                    "predicted_label": "Missed",
                    "box": [round(g.x1, 1), round(g.y1, 1), round(g.x2, 1), round(g.y2, 1)],
                })

        # Unmatched predictions -> Background FP (or Background Uncertain)
        for pi, p in enumerate(classified):
            if pi in matched_pred:
                continue
            matrix["Background"][p.label] += 1
            if p.label == LABEL_UNCERTAIN:
                uncertain_on_bg += 1
            else:
                fp[p.label] += 1
                if len(fp_cases) < max_cases:
                    fp_cases.append({
                        "image": img_name,
                        "type": "background_false_positive",
                        "true_label": "Background",
                        "predicted_label": p.label,
                        "confidence": p.confidence,
                        "box": [round(p.x1, 1), round(p.y1, 1), round(p.x2, 1), round(p.y2, 1)],
                    })

    per_class: Dict[str, Dict[str, float]] = {}
    for cls in classes:
        c_tp, c_fp, c_fn = tp[cls], fp[cls], fn[cls]
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        rec = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        total_gt_cls = c_tp + c_fn
        per_class[cls] = {
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "uncertain_on_gt": uncertain_on_gt[cls],
            "gt_count": total_gt_cls,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fp_rate": round(c_fp / max(1, c_tp + c_fp), 4),
            "fn_rate": round(c_fn / max(1, total_gt_cls), 4),
        }

    # Critical safety error: bare-headed worker misclassified as Helmet
    critical_false_helmets = matrix[LABEL_NO_HELMET][LABEL_HELMET]
    total_no_helmet_gt = sum(matrix[LABEL_NO_HELMET].values())

    return {
        "thresholds": {
            "helmet_min_conf": helmet_min_conf,
            "no_helmet_min_conf": no_helmet_min_conf,
            "uncertain_min_conf": uncertain_min_conf,
            "conflict_margin": conflict_margin,
            "match_iou": match_iou,
        },
        "per_class": per_class,
        "confusion_matrix": matrix,
        "uncertain_on_background": uncertain_on_bg,
        "critical_no_helmet_predicted_as_helmet": critical_false_helmets,
        "critical_false_helmet_rate": round(critical_false_helmets / max(1, total_no_helmet_gt), 4),
        "false_positive_cases": fp_cases,
        "false_negative_cases": fn_cases,
    }


def evaluate_video_stability(
    model,
    model_cls_map: Dict[int, str],
    video_path: Path,
    *,
    imgsz: int = 640,
    device: str = "cpu",
    raw_conf: float = 0.20,
    iou: float = 0.45,
    helmet_min_conf: float = 0.55,
    no_helmet_min_conf: float = 0.40,
    uncertain_min_conf: float = 0.28,
    save_video: Optional[Path] = None,
    max_frames: int = 300,
) -> Dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps_in = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    tracker = ByteTrackLite(
        high_conf_threshold=max(0.40, no_helmet_min_conf),
        low_conf_threshold=raw_conf,
        uncertain_min_conf=uncertain_min_conf,
    )
    writer = None
    latencies_ms: List[float] = []
    raw_flips = 0
    stable_flips = 0
    prev_raw_by_track: Dict[int, str] = {}
    prev_stable_by_track: Dict[int, str] = {}
    frames = 0

    try:
        while frames < max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if save_video and writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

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
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            raw_dets: List[RawDetection] = []
            if res and getattr(res[0], "boxes", None) is not None and len(res[0].boxes) > 0:
                boxes = res[0].boxes
                for coords, cf, cid in zip(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy().astype(int),
                ):
                    canonical = model_cls_map.get(int(cid))
                    if canonical is None:
                        continue
                    raw_dets.append(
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

            fused = fuse_ensemble_detections(
                raw_dets,
                [],
                helmet_min_conf=helmet_min_conf,
                no_helmet_min_conf=no_helmet_min_conf,
                uncertain_min_conf=uncertain_min_conf,
                keep_low_conf_for_tracking=True,
            )
            tracked = tracker.update(fused, frames, timestamp=frames / max(1.0, fps_in))
            for d in tracked:
                if d.track_id is None:
                    continue
                rl = d.raw_label or d.label
                if d.track_id in prev_raw_by_track and prev_raw_by_track[d.track_id] != rl:
                    if {prev_raw_by_track[d.track_id], rl} == {LABEL_HELMET, LABEL_NO_HELMET}:
                        raw_flips += 1
                prev_raw_by_track[d.track_id] = rl

                if d.track_id in prev_stable_by_track and prev_stable_by_track[d.track_id] != d.label:
                    if {prev_stable_by_track[d.track_id], d.label} == {LABEL_HELMET, LABEL_NO_HELMET}:
                        stable_flips += 1
                prev_stable_by_track[d.track_id] = d.label

            if writer is not None:
                writer.write(draw_detections(frame, tracked))
            frames += 1
    finally:
        if writer is not None:
            writer.release()
        cap.release()

    total_t, h_t, nh_t, u_t = tracker.summary_counts()
    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    return {
        "video": str(video_path),
        "frames_evaluated": frames,
        "unique_tracks": total_t,
        "helmet_tracks": h_t,
        "no_helmet_tracks": nh_t,
        "uncertain_tracks": u_t,
        "raw_helmet_no_helmet_flips": raw_flips,
        "stabilized_helmet_no_helmet_flips": stable_flips,
        "avg_latency_ms": round(avg_ms, 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        "saved_video": str(save_video) if save_video else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO safety helmet model on unseen data.")
    parser.add_argument("--model", type=Path, required=True, help="Path to YOLO .pt weights file.")
    parser.add_argument("--data", type=Path, default=None, help="YOLO data.yaml path (uses --split).")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--images", type=Path, default=None, help="Directory of unseen images.")
    parser.add_argument("--labels", type=Path, default=None, help="Directory of matching YOLO .txt labels.")
    parser.add_argument("--video", type=Path, default=None, help="Optional unseen video for stability evaluation.")
    parser.add_argument("--save-video", type=Path, default=None, help="Optional output annotated video path.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--raw-conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--helmet-min-conf", type=float, default=0.55)
    parser.add_argument("--no-helmet-min-conf", type=float, default=0.40)
    parser.add_argument("--uncertain-min-conf", type=float, default=0.28)
    parser.add_argument("--conflict-margin", type=float, default=0.15)
    parser.add_argument("--sweep-thresholds", action="store_true", help="Test candidate thresholds on dataset.")
    parser.add_argument("--run-val", action="store_true", help="Also run Ultralytics model.val() for mAP50/mAP50-95.")
    parser.add_argument("--output-json", type=Path, default=Path("evaluation_report.json"))
    args = parser.parse_args()

    if not args.model.is_file():
        print(f"Error: model weights not found at {args.model}", file=sys.stderr)
        return 1

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    raw_names = {int(k): str(v) for k, v in (model.names or {}).items()}
    model_cls_map, mapped_h, mapped_nh, unmapped = map_class_names(raw_names)
    params = sum(p.numel() for p in model.model.parameters())

    report: Dict = {
        "model_path": str(args.model),
        "model_size_mb": round(args.model.stat().st_size / (1024 * 1024), 2),
        "parameters": params,
        "device": args.device,
        "imgsz": args.imgsz,
        "class_names": raw_names,
        "mapped_helmet_classes": mapped_h,
        "mapped_no_helmet_classes": mapped_nh,
        "unmapped_classes": unmapped,
    }

    if args.video is not None:
        report["video_evaluation"] = evaluate_video_stability(
            model,
            model_cls_map,
            args.video,
            imgsz=args.imgsz,
            device=args.device,
            raw_conf=args.raw_conf,
            iou=args.iou,
            helmet_min_conf=args.helmet_min_conf,
            no_helmet_min_conf=args.no_helmet_min_conf,
            uncertain_min_conf=args.uncertain_min_conf,
            save_video=args.save_video,
        )

    images_dir: Optional[Path] = args.images
    labels_dir: Optional[Path] = args.labels
    gt_cls_map = dict(model_cls_map)

    if args.data is not None:
        if not args.data.is_file():
            print(f"Error: data.yaml not found at {args.data}", file=sys.stderr)
            return 1
        images_dir, labels_dir, gt_cls_map = _resolve_split_dirs(args.data, args.split)
        if args.run_val:
            val_res = model.val(data=str(args.data), split=args.split, imgsz=args.imgsz, device=args.device)
            report["ultralytics_val"] = {
                "precision": round(float(val_res.box.mp), 4),
                "recall": round(float(val_res.box.mr), 4),
                "mAP50": round(float(val_res.box.map50), 4),
                "mAP50_95": round(float(val_res.box.map), 4),
            }

    if images_dir is not None:
        if not images_dir.is_dir():
            print(f"Error: images directory not found: {images_dir}", file=sys.stderr)
            return 1
        image_files = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not image_files:
            print(f"Error: no images found in {images_dir}", file=sys.stderr)
            return 1

        # Warmup inference once for fair latency numbers
        first_img = cv2.imread(str(image_files[0]))
        if first_img is not None:
            model.predict(source=first_img, conf=args.raw_conf, imgsz=args.imgsz, device=args.device, verbose=False)

        image_records: List[Dict] = []
        latencies_ms: List[float] = []
        for img_path in image_files:
            frame = cv2.imread(str(img_path))
            if frame is None or frame.size == 0:
                continue
            h, w = frame.shape[:2]
            t0 = time.perf_counter()
            res = model.predict(
                source=frame,
                conf=args.raw_conf,
                iou=args.iou,
                imgsz=args.imgsz,
                agnostic_nms=False,
                device=args.device,
                verbose=False,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            raw_preds: List[RawDetection] = []
            if res and getattr(res[0], "boxes", None) is not None and len(res[0].boxes) > 0:
                boxes = res[0].boxes
                for coords, cf, cid in zip(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy().astype(int),
                ):
                    canonical = model_cls_map.get(int(cid))
                    if canonical is None:
                        continue
                    raw_preds.append(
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

            gt_boxes: List[BoxItem] = []
            if labels_dir is not None:
                lbl_path = labels_dir / f"{img_path.stem}.txt"
                gt_boxes = load_yolo_ground_truth(lbl_path, w, h, gt_cls_map)

            image_records.append({
                "image": img_path.name,
                "gt": gt_boxes,
                "raw_preds": raw_preds,
            })

        avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        report["inference_speed"] = {
            "images_evaluated": len(image_records),
            "avg_latency_ms": round(avg_ms, 2),
            "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
            "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
            "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        }

        if labels_dir is not None and labels_dir.is_dir():
            report["evaluation"] = evaluate_predictions(
                image_records,
                match_iou=args.match_iou,
                helmet_min_conf=args.helmet_min_conf,
                no_helmet_min_conf=args.no_helmet_min_conf,
                uncertain_min_conf=args.uncertain_min_conf,
                conflict_margin=args.conflict_margin,
            )

            if args.sweep_thresholds:
                sweep_results = []
                for h_th in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
                    for nh_th in (0.30, 0.35, 0.40, 0.45, 0.50):
                        ev = evaluate_predictions(
                            image_records,
                            match_iou=args.match_iou,
                            helmet_min_conf=h_th,
                            no_helmet_min_conf=nh_th,
                            uncertain_min_conf=min(args.uncertain_min_conf, nh_th),
                            conflict_margin=args.conflict_margin,
                            max_cases=0,
                        )
                        sweep_results.append({
                            "helmet_min_conf": h_th,
                            "no_helmet_min_conf": nh_th,
                            "helmet_f1": ev["per_class"][LABEL_HELMET]["f1"],
                            "no_helmet_f1": ev["per_class"][LABEL_NO_HELMET]["f1"],
                            "critical_false_helmet_rate": ev["critical_false_helmet_rate"],
                            "critical_no_helmet_as_helmet": ev["critical_no_helmet_predicted_as_helmet"],
                        })
                report["threshold_sweep"] = sorted(
                    sweep_results,
                    key=lambda r: (r["critical_false_helmet_rate"], -(r["helmet_f1"] + r["no_helmet_f1"])),
                )
        else:
            report["note"] = "No --labels directory supplied; only inference speed was measured."

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {args.output_json.resolve()}")
    if "evaluation" in report:
        ev = report["evaluation"]
        print(f"Helmet   : P={ev['per_class'][LABEL_HELMET]['precision']} R={ev['per_class'][LABEL_HELMET]['recall']} F1={ev['per_class'][LABEL_HELMET]['f1']}")
        print(f"No Helmet: P={ev['per_class'][LABEL_NO_HELMET]['precision']} R={ev['per_class'][LABEL_NO_HELMET]['recall']} F1={ev['per_class'][LABEL_NO_HELMET]['f1']}")
        print(f"Critical (No Helmet -> Helmet): {ev['critical_no_helmet_predicted_as_helmet']} ({ev['critical_false_helmet_rate']*100:.1f}%)")
    if "inference_speed" in report:
        sp = report["inference_speed"]
        print(f"Speed    : avg={sp['avg_latency_ms']} ms | p95={sp['p95_latency_ms']} ms | {sp['fps']} FPS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
