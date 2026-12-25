"""Prepare Kaggle safety helmet datasets for YOLOv8 training (2 classes: Helmet, No Helmet).

Supported Kaggle presets:
  - andrewmvd/hard-hat-detection (Pascal VOC XML -> YOLO, maps helmet->0, head->1)
  - snehilsanyal/construction-site-safety-image-dataset-roboflow (YOLO 10-class -> 2-class)
  - vodan37/yolo-helmethead (YOLO 2-class head/helmet -> 0: Helmet, 1: No Helmet)

Usage examples:
  # Auto-download from Kaggle using kagglehub and prepare dataset
  python training/prepare_kaggle_dataset.py --dataset andrewmvd/hard-hat-detection --output-dir dataset/safety-helmet

  # Convert an already-downloaded and extracted Kaggle dataset folder
  python training/prepare_kaggle_dataset.py --dataset andrewmvd/hard-hat-detection --input-dir ./raw_kaggle --output-dir dataset/safety-helmet
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

HELMET_CLASS_ALIASES = {
    "helmet",
    "hardhat",
    "hard_hat",
    "safety_helmet",
    "with_helmet",
    "wearing_helmet",
}

NO_HELMET_CLASS_ALIASES = {
    "no_helmet",
    "without_helmet",
    "no_hardhat",
    "no_hard_hat",
    "without_hardhat",
    "without_hard_hat",
    "head",
    "bare_head",
}

PRESET_YOLO_CLASS_NAMES: Dict[str, Dict[int, str]] = {
    "snehilsanyal/construction-site-safety-image-dataset-roboflow": {
        0: "Hardhat",
        1: "Mask",
        2: "NO-Hardhat",
        3: "NO-Mask",
        4: "NO-Safety Vest",
        5: "Person",
        6: "Safety Cone",
        7: "Safety Vest",
        8: "machinery",
        9: "vehicle",
    },
    "vodan37/yolo-helmethead": {
        0: "head",
        1: "helmet",
    },
}


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def map_label_to_id(raw_label: str) -> Optional[int]:
    """Map raw label name to 0 (Helmet), 1 (No Helmet), or None (skip)."""
    norm = normalize_name(raw_label)
    if norm in NO_HELMET_CLASS_ALIASES:
        return 1
    if norm in HELMET_CLASS_ALIASES:
        return 0
    return None


def download_kaggle_dataset(dataset_slug: str) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit(
            "kagglehub is not installed. Run `pip install kagglehub` (or pass --input-dir with "
            "a manually downloaded Kaggle dataset folder)."
        ) from exc

    print(f"Downloading Kaggle dataset: {dataset_slug} ...")
    downloaded = kagglehub.dataset_download(dataset_slug)
    return Path(downloaded)


def parse_voc_xml(xml_path: Path) -> Tuple[List[str], Counter]:
    """Convert a Pascal VOC XML annotation file to normalized YOLO label lines."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    if size_node is None:
        return [], Counter()

    width = float(size_node.findtext("width", "0"))
    height = float(size_node.findtext("height", "0"))
    if width <= 0 or height <= 0:
        return [], Counter()

    lines: List[str] = []
    counts: Counter = Counter()

    for obj in root.findall("object"):
        raw_name = obj.findtext("name", "").strip()
        cls_id = map_label_to_id(raw_name)
        if cls_id is None:
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = max(0.0, min(width, float(bndbox.findtext("xmin", "0"))))
        ymin = max(0.0, min(height, float(bndbox.findtext("ymin", "0"))))
        xmax = max(0.0, min(width, float(bndbox.findtext("xmax", "0"))))
        ymax = max(0.0, min(height, float(bndbox.findtext("ymax", "0"))))

        box_w = xmax - xmin
        box_h = ymax - ymin
        if box_w <= 1.0 or box_h <= 1.0:
            continue

        x_center = (xmin + box_w / 2.0) / width
        y_center = (ymin + box_h / 2.0) / height
        norm_w = box_w / width
        norm_h = box_h / height

        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        norm_w = max(0.0, min(1.0, norm_w))
        norm_h = max(0.0, min(1.0, norm_h))

        lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
        counts[cls_id] += 1

    return lines, counts


def load_source_yolo_names(input_dir: Path, dataset_slug: str) -> Dict[int, str]:
    """Resolve class index -> name mapping from data.yaml, classes.txt, or preset."""
    for yaml_candidate in sorted(input_dir.rglob("*.yaml")):
        try:
            cfg = yaml.safe_load(yaml_candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(cfg, dict) and "names" in cfg:
            names = cfg["names"]
            if isinstance(names, list):
                return {idx: str(n) for idx, n in enumerate(names)}
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}

    for txt_candidate in sorted(input_dir.rglob("classes.txt")):
        lines = [line.strip() for line in txt_candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            return {idx: name for idx, name in enumerate(lines)}

    if dataset_slug in PRESET_YOLO_CLASS_NAMES:
        return dict(PRESET_YOLO_CLASS_NAMES[dataset_slug])

    raise ValueError(
        "Could not determine YOLO class names. Add a data.yaml or classes.txt inside --input-dir, "
        "or use a supported --dataset preset."
    )


def remap_yolo_label_file(label_path: Path, id_remap: Dict[int, int]) -> Tuple[List[str], Counter]:
    lines: List[str] = []
    counts: Counter = Counter()

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        try:
            src_cls = int(float(parts[0]))
            xc, yc, bw, bh = (float(p) for p in parts[1:5])
        except ValueError:
            continue

        dst_cls = id_remap.get(src_cls)
        if dst_cls is None:
            continue

        xc = max(0.0, min(1.0, xc))
        yc = max(0.0, min(1.0, yc))
        bw = max(0.0, min(1.0, bw))
        bh = max(0.0, min(1.0, bh))
        if bw <= 0.0 or bh <= 0.0:
            continue

        lines.append(f"{dst_cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        counts[dst_cls] += 1

    return lines, counts


def _reset_output_dirs(output_dir: Path) -> None:
    for split in ("train", "val", "test"):
        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)


def _write_data_yaml(output_dir: Path) -> Path:
    data_yaml = output_dir / "data.yaml"
    cfg = {
        "path": str(output_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 2,
        "names": {
            0: "Helmet",
            1: "No Helmet",
        },
    }
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return data_yaml


def _split_items(items: List, train_ratio: float, val_ratio: float, seed: int) -> Dict[str, List]:
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def _find_matching_image(stem: str, image_index: Dict[str, Path]) -> Optional[Path]:
    return image_index.get(stem)


def convert_voc_dataset(
    input_dir: Path,
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, Counter]:
    xml_files = sorted(input_dir.rglob("*.xml"))
    if not xml_files:
        raise ValueError(f"No Pascal VOC XML files found under {input_dir}")

    image_index: Dict[str, Path] = {}
    for path in input_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_index.setdefault(path.stem, path)

    pairs: List[Tuple[Path, Path]] = []
    for xml_path in xml_files:
        img_path = _find_matching_image(xml_path.stem, image_index)
        if img_path is not None:
            pairs.append((img_path, xml_path))

    if not pairs:
        raise ValueError("Found XML annotations, but no matching image files.")

    splits = _split_items(pairs, train_ratio, val_ratio, seed)
    _reset_output_dirs(output_dir)

    summary: Dict[str, Counter] = {split: Counter() for split in ("train", "val", "test")}
    for split, split_pairs in splits.items():
        for img_path, xml_path in split_pairs:
            lines, counts = parse_voc_xml(xml_path)
            if not lines:
                summary[split]["skipped_empty"] += 1
                continue

            dest_img = output_dir / "images" / split / img_path.name
            dest_lbl = output_dir / "labels" / split / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dest_img)
            dest_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            summary[split]["images"] += 1
            summary[split]["helmet_boxes"] += counts[0]
            summary[split]["no_helmet_boxes"] += counts[1]

    return summary


def _detect_split_from_path(path: Path) -> Optional[str]:
    lowered = {part.lower() for part in path.parts}
    if "train" in lowered:
        return "train"
    if "val" in lowered or "valid" in lowered or "validation" in lowered:
        return "val"
    if "test" in lowered:
        return "test"
    return None


def convert_yolo_dataset(
    input_dir: Path,
    output_dir: Path,
    dataset_slug: str,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, Counter]:
    src_names = load_source_yolo_names(input_dir, dataset_slug)
    id_remap: Dict[int, int] = {}
    for src_id, raw_name in src_names.items():
        mapped = map_label_to_id(raw_name)
        if mapped is not None:
            id_remap[src_id] = mapped

    if not id_remap:
        raise ValueError(f"None of source classes {src_names} match helmet/no-helmet labels.")

    label_files = [
        p for p in sorted(input_dir.rglob("*.txt"))
        if p.name.lower() not in {"classes.txt", "readme.txt", "requirements.txt"}
    ]
    if not label_files:
        raise ValueError(f"No YOLO label .txt files found under {input_dir}")

    # Group images by (split, stem) when pre-split, else by stem
    presplit_pairs: Dict[str, List[Tuple[Path, Path]]] = {"train": [], "val": [], "test": []}
    unsplit_pairs: List[Tuple[Path, Path]] = []

    for lbl_path in label_files:
        split = _detect_split_from_path(lbl_path)
        img_candidate: Optional[Path] = None

        # Standard YOLO sibling path: .../labels/<split>/<stem>.txt -> .../images/<split>/<stem>.<ext>
        parts = list(lbl_path.parts)
        for idx in range(len(parts) - 1, -1, -1):
            if parts[idx].lower() == "labels":
                img_parts = list(parts)
                img_parts[idx] = "images"
                img_base = Path(*img_parts).with_suffix("")
                for ext in IMAGE_EXTENSIONS:
                    cand = img_base.with_suffix(ext)
                    if cand.is_file():
                        img_candidate = cand
                        break
                break

        if img_candidate is None:
            for ext in IMAGE_EXTENSIONS:
                cand = lbl_path.with_suffix(ext)
                if cand.is_file():
                    img_candidate = cand
                    break

        if img_candidate is None:
            continue

        if split is not None:
            presplit_pairs[split].append((img_candidate, lbl_path))
        else:
            unsplit_pairs.append((img_candidate, lbl_path))

    has_presplit = any(presplit_pairs.values())
    splits = presplit_pairs if has_presplit else _split_items(unsplit_pairs, train_ratio, val_ratio, seed)

    if not any(splits.values()):
        raise ValueError("Found YOLO label files, but no matching image files.")

    _reset_output_dirs(output_dir)
    summary: Dict[str, Counter] = {split: Counter() for split in ("train", "val", "test")}

    for split, split_pairs in splits.items():
        for img_path, lbl_path in split_pairs:
            lines, counts = remap_yolo_label_file(lbl_path, id_remap)
            if not lines:
                summary[split]["skipped_empty"] += 1
                continue

            dest_img = output_dir / "images" / split / img_path.name
            dest_lbl = output_dir / "labels" / split / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dest_img)
            dest_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            summary[split]["images"] += 1
            summary[split]["helmet_boxes"] += counts[0]
            summary[split]["no_helmet_boxes"] += counts[1]

    print(f"Source YOLO classes: {src_names}")
    print(f"Applied class remap (0=Helmet, 1=No Helmet): {id_remap}")
    return summary


def detect_annotation_format(input_dir: Path) -> str:
    has_xml = any(input_dir.rglob("*.xml"))
    if has_xml:
        return "voc"
    return "yolo"


def prepare_dataset(
    *,
    dataset_slug: str,
    input_dir: Optional[Path],
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Path:
    source_dir = input_dir if input_dir is not None else download_kaggle_dataset(dataset_slug)
    if not source_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {source_dir}")

    fmt = detect_annotation_format(source_dir)
    print(f"Detected annotation format: {fmt.upper()} in {source_dir}")

    if fmt == "voc":
        summary = convert_voc_dataset(source_dir, output_dir, train_ratio, val_ratio, seed)
    else:
        summary = convert_yolo_dataset(source_dir, output_dir, dataset_slug, train_ratio, val_ratio, seed)

    data_yaml = _write_data_yaml(output_dir)

    print("\nDataset preparation summary:")
    for split in ("train", "val", "test"):
        st = summary[split]
        print(
            f"  {split:5s}: {st['images']:5d} images | "
            f"Helmet boxes: {st['helmet_boxes']:6d} | "
            f"No Helmet boxes: {st['no_helmet_boxes']:6d} | "
            f"Skipped empty: {st['skipped_empty']:4d}"
        )
    print(f"\nGenerated YOLOv8 config: {data_yaml.resolve()}")
    return data_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Kaggle safety helmet dataset for YOLOv8.")
    parser.add_argument(
        "--dataset",
        default="andrewmvd/hard-hat-detection",
        help="Kaggle dataset slug (default: andrewmvd/hard-hat-detection).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional path to an already downloaded & extracted Kaggle dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/safety-helmet"),
        help="Destination directory for YOLOv8 images/labels splits and data.yaml.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.80, help="Train split ratio (default: 0.80).")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Val split ratio (default: 0.10).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits.")
    args = parser.parse_args()

    if not (0.0 < args.train_ratio < 1.0 and 0.0 < args.val_ratio < 1.0 and args.train_ratio + args.val_ratio < 1.0):
        print("Error: train-ratio and val-ratio must be in (0, 1) and sum to < 1.0.", file=sys.stderr)
        return 1

    prepare_dataset(
        dataset_slug=args.dataset,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
