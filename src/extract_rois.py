from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
from typing import Any

try:
    from PIL import Image, ImageOps
except ImportError:
    sys.exit("Pillow is not installed. Install it with: pip install pillow")

SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "corrosion", 1: "crack", 2: "dent"}

# Duplicate/noisy files excluded based on check_test_duplicates.py and visual review
DEFAULT_EXCLUDES = (
    "IMG60_jpg.rf.cb4335b0baccf3151ba23c00deb92398.jpg",
    "IMG61_jpg.rf.fbaad05d45ebbc9af8cdf07a3963aa28.jpg",
)

CSV_COLUMNS = [
    "patch_path",
    "source_image_id",
    "split",
    "class",
    "class_id",
    "orig_w",
    "orig_h",
    "orig_area",
    "orig_aspect_ratio",
    "area_fraction",
    "crop_w",
    "crop_h",
    "was_clipped",
    "img_w",
    "img_h",
    "image_file",
    "box_idx",
]


def extract_source_id(filename: str) -> str:
    marker = ".rf."
    if marker in filename:
        return filename.split(marker, 1)[0]
    return Path(filename).stem


def build_patch_filename(stem: str, box_idx: int, ext: str) -> str:
    # Shorten unusually long filenames deterministically to reduce Windows MAX_PATH risk
    if len(stem) <= 64:
        safe_stem = stem
    else:
        short_hash = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8]
        safe_stem = f"{stem[:40]}_{short_hash}"
    return f"{safe_stem}_b{box_idx:02d}.{ext}"


def to_relative_posix(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_excludes(exclude_file: Path | None) -> set[str]:
    names = set(DEFAULT_EXCLUDES)
    if exclude_file is not None:
        if not exclude_file.is_file():
            sys.exit(f"Exclusion file not found: {exclude_file}")
        names = {
            line.strip()
            for line in exclude_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
    return names


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(sorted_vals[low])
    frac = pos - low
    return float(sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac)


def compute_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": 0, "p25": 0, "median": 0, "mean": 0, "p75": 0, "max": 0}
    sv = sorted(values)
    return {
        "n": len(sv),
        "min": round(sv[0], 4),
        "p25": round(percentile(sv, 0.25), 4),
        "median": round(percentile(sv, 0.50), 4),
        "mean": round(statistics.fmean(sv), 4),
        "p75": round(percentile(sv, 0.75), 4),
        "max": round(sv[-1], 4),
    }


def format_num(val: float, decimals: int = 1) -> str:
    if decimals == 0:
        return f"{int(round(val)):,}"
    return f"{val:,.{decimals}f}"


def parse_yolo_line(line: str, label_path: Path, line_no: int) -> tuple[int, float, float, float, float]:
    parts = line.split()
    if len(parts) != 5:
        sys.exit(f"Unexpected label format ({label_path}:{line_no}): {line!r}")
    try:
        class_id = int(parts[0])
        cx, cy, bw, bh = (float(x) for x in parts[1:])
    except ValueError as exc:
        sys.exit(f"Label numeric conversion error ({label_path}:{line_no}): {exc}")
    if class_id not in CLASS_NAMES:
        sys.exit(f"Undefined class ID ({label_path}:{line_no}): {class_id}")
    return class_id, cx, cy, bw, bh


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preserves the original splits, extracts ROIs with 10% context padding, and generates metadata CSV and numerical EDA."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"), help="Raw dataset root directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("patches"), help="Directory for extracted ROI patches.")
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path("outputs/roi_metadata.csv"),
        help="Output metadata CSV path.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=Path("outputs/roi_extraction_summary.json"),
        help="Numerical summary JSON path.",
    )
    parser.add_argument(
        "--pad-ratio",
        type=float,
        default=0.10,
        help="Context padding ratio added to each box edge (default: 0.10).",
    )
    parser.add_argument(
        "--format",
        choices=("png", "jpg"),
        default="png",
        help="Patch output format (lossless PNG is recommended).",
    )
    parser.add_argument(
        "--exclude-file",
        type=Path,
        default=None,
        help="Optional text file containing excluded filenames, one per line (IMG60 and IMG61 are used when omitted).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean the existing --out-dir directory before starting.",
    )
    args = parser.parse_args()

    if args.pad_ratio < 0:
        sys.exit("--pad-ratio cannot be negative.")

    project_root = Path.cwd()
    data_dir = args.data_dir
    out_dir = args.out_dir
    ext = args.format
    excludes = load_excludes(args.exclude_file)

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    elif out_dir.exists() and any(out_dir.iterdir()):
        print(f"WARNING: '{out_dir}' is not empty; files with the same name will be overwritten (use --clean to start fresh).")

    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for cls_name in CLASS_NAMES.values():
            (out_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    matched_excludes: list[str] = []
    matched_exclude_names: set[str] = set()
    split_summary: dict[str, dict[str, Any]] = {}
    skipped_boxes: list[dict[str, Any]] = []

    split_sources_all: dict[str, set[str]] = {s: set() for s in SPLITS}
    split_sources_nonempty: dict[str, set[str]] = {s: set() for s in SPLITS}

    for split in SPLITS:
        images_dir = data_dir / split / "images"
        labels_dir = data_dir / split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            sys.exit(f"Missing directory: {images_dir} or {labels_dir}")

        img_count = 0
        excluded_count = 0
        empty_label_count = 0
        raw_box_count = 0
        roi_count = 0
        clipped_count = 0
        class_counter: Counter[str] = Counter()

        for img_path in sorted(images_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            if img_path.name in excludes:
                excluded_count += 1
                matched_exclude_names.add(img_path.name)
                matched_excludes.append(f"{split}/{img_path.name}")
                continue

            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                sys.exit(f"Label file missing: {lbl_path}")

            img_count += 1
            source_id = extract_source_id(img_path.name)
            split_sources_all[split].add(source_id)

            raw_lines = [
                ln.strip()
                for ln in lbl_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if not raw_lines:
                empty_label_count += 1
                continue

            with Image.open(img_path) as im:
                rgb_img = ImageOps.exif_transpose(im).convert("RGB")
                img_w, img_h = rgb_img.size

                img_had_roi = False
                for box_idx, line in enumerate(raw_lines):
                    raw_box_count += 1
                    class_id, cx, cy, bw, bh = parse_yolo_line(line, lbl_path, box_idx + 1)
                    cls_name = CLASS_NAMES[class_id]

                    # Raw pixel bounds before padding, clamped to the image
                    raw_x1 = max(0, min(img_w, round((cx - bw / 2.0) * img_w)))
                    raw_y1 = max(0, min(img_h, round((cy - bh / 2.0) * img_h)))
                    raw_x2 = max(0, min(img_w, round((cx + bw / 2.0) * img_w)))
                    raw_y2 = max(0, min(img_h, round((cy + bh / 2.0) * img_h)))
                    orig_w = raw_x2 - raw_x1
                    orig_h = raw_y2 - raw_y1

                    if orig_w <= 0 or orig_h <= 0:
                        skipped_boxes.append(
                            {"split": split, "image": img_path.name, "box_idx": box_idx, "reason": "zero_orig_size"}
                        )
                        continue

                    # Context padding (pad_ratio * orig_w / orig_h on each edge) plus border clipping
                    pad_x = orig_w * args.pad_ratio
                    pad_y = orig_h * args.pad_ratio
                    unclipped_x1 = round(raw_x1 - pad_x)
                    unclipped_y1 = round(raw_y1 - pad_y)
                    unclipped_x2 = round(raw_x2 + pad_x)
                    unclipped_y2 = round(raw_y2 + pad_y)

                    crop_x1 = max(0, unclipped_x1)
                    crop_y1 = max(0, unclipped_y1)
                    crop_x2 = min(img_w, unclipped_x2)
                    crop_y2 = min(img_h, unclipped_y2)
                    was_clipped = (
                        unclipped_x1 < 0
                        or unclipped_y1 < 0
                        or unclipped_x2 > img_w
                        or unclipped_y2 > img_h
                    )

                    crop_w = crop_x2 - crop_x1
                    crop_h = crop_y2 - crop_y1
                    if crop_w <= 0 or crop_h <= 0:
                        skipped_boxes.append(
                            {"split": split, "image": img_path.name, "box_idx": box_idx, "reason": "zero_crop_size"}
                        )
                        continue

                    patch_name = build_patch_filename(img_path.stem, box_idx, ext)
                    patch_abs = out_dir / split / cls_name / patch_name
                    patch_img = rgb_img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
                    if ext == "png":
                        patch_img.save(patch_abs, format="PNG")
                    else:
                        patch_img.save(patch_abs, format="JPEG", quality=95)

                    orig_area = orig_w * orig_h
                    rows.append(
                        {
                            "patch_path": to_relative_posix(patch_abs, project_root),
                            "source_image_id": source_id,
                            "split": split,
                            "class": cls_name,
                            "class_id": class_id,
                            "orig_w": orig_w,
                            "orig_h": orig_h,
                            "orig_area": orig_area,
                            "orig_aspect_ratio": round(orig_w / orig_h, 4),
                            "area_fraction": round(orig_area / (img_w * img_h), 6),
                            "crop_w": crop_w,
                            "crop_h": crop_h,
                            "was_clipped": int(was_clipped),
                            "img_w": img_w,
                            "img_h": img_h,
                            "image_file": img_path.name,
                            "box_idx": box_idx,
                        }
                    )

                    roi_count += 1
                    class_counter[cls_name] += 1
                    if was_clipped:
                        clipped_count += 1
                    img_had_roi = True

                if img_had_roi:
                    split_sources_nonempty[split].add(source_id)

        split_summary[split] = {
            "images_processed": img_count,
            "images_excluded": excluded_count,
            "empty_label_files": empty_label_count,
            "raw_boxes": raw_box_count,
            "extracted_rois": roi_count,
            "clipped_rois": clipped_count,
            "unique_source_id_all": len(split_sources_all[split]),
            "unique_source_id_with_roi": len(split_sources_nonempty[split]),
            "class_counts": {CLASS_NAMES[c]: class_counter[CLASS_NAMES[c]] for c in sorted(CLASS_NAMES)},
        }
        print(
            f"[{split.upper()}] images={img_count} (excluded={excluded_count}, empty={empty_label_count}) "
            f"-> ROI={roi_count} (clipped={clipped_count})"
        )

    unmatched_excludes = sorted(excludes - matched_exclude_names)

    # Write metadata CSV
    args.metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.metadata_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    # Leakage check after cropping
    leakage_all: dict[str, int] = {}
    leakage_nonempty: dict[str, int] = {}
    for a, b in combinations(SPLITS, 2):
        leakage_all[f"{a}_vs_{b}"] = len(split_sources_all[a] & split_sources_all[b])
        leakage_nonempty[f"{a}_vs_{b}"] = len(split_sources_nonempty[a] & split_sources_nonempty[b])

    # Class weights (sklearn "balanced" formula for train: N / (K * n_c))
    train_total = split_summary["train"]["extracted_rois"]
    n_classes = len(CLASS_NAMES)
    train_class_weights = {
        cls_name: round(train_total / (n_classes * split_summary["train"]["class_counts"][cls_name]), 4)
        if split_summary["train"]["class_counts"][cls_name] > 0
        else 0.0
        for cls_name in (CLASS_NAMES[c] for c in sorted(CLASS_NAMES))
    }

    # Statistics: all ROIs (per class and overall) and split x class
    by_class_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_split_class_rows: dict[str, dict[str, list[dict[str, Any]]]] = {s: defaultdict(list) for s in SPLITS}
    for r in rows:
        by_class_rows[r["class"]].append(r)
        by_split_class_rows[r["split"]][r["class"]].append(r)

    metrics = ("orig_w", "orig_h", "orig_area", "orig_aspect_ratio", "crop_w", "crop_h")
    stats_all_by_class: dict[str, dict[str, Any]] = {}
    for cls_name in [CLASS_NAMES[c] for c in sorted(CLASS_NAMES)] + ["ALL"]:
        subset = rows if cls_name == "ALL" else by_class_rows[cls_name]
        stats_all_by_class[cls_name] = {
            m: compute_stats([float(r[m]) for r in subset]) for m in metrics
        }

    stats_by_split_class: dict[str, dict[str, dict[str, Any]]] = {}
    for split in SPLITS:
        stats_by_split_class[split] = {}
        for cls_name in (CLASS_NAMES[c] for c in sorted(CLASS_NAMES)):
            subset = by_split_class_rows[split][cls_name]
            stats_by_split_class[split][cls_name] = {
                m: compute_stats([float(r[m]) for r in subset]) for m in ("orig_w", "orig_h", "orig_area")
            }

    small_boxes = {
        "min_orig_side_lt_32": sum(1 for r in rows if min(r["orig_w"], r["orig_h"]) < 32),
        "min_orig_side_lt_64": sum(1 for r in rows if min(r["orig_w"], r["orig_h"]) < 64),
        "min_crop_side_lt_32": sum(1 for r in rows if min(r["crop_w"], r["crop_h"]) < 32),
        "min_crop_side_lt_64": sum(1 for r in rows if min(r["crop_w"], r["crop_h"]) < 64),
    }

    # --- Terminal Report ---
    total_images = sum(split_summary[s]["images_processed"] for s in SPLITS)
    total_rois = len(rows)
    total_clipped = sum(split_summary[s]["clipped_rois"] for s in SPLITS)

    print("\n" + "=" * 78)
    print("ROI EXTRACTION AND NUMERICAL EDA REPORT")
    print("=" * 78)
    print(f"Padding: {args.pad_ratio * 100:.0f}% on each edge (outside border -> clip) | Format: {ext.upper()}")
    print(f"Excluded ({len(matched_excludes)}): {matched_excludes}")
    if unmatched_excludes:
        print(f"WARNING - Exclusion names not found on disk: {unmatched_excludes}")
    print(f"Processed images: {total_images} | Total ROI: {total_rois} | Border-clipped: {total_clipped} | Skipped boxes: {len(skipped_boxes)}")

    print("\n--- 1. Post-Crop Split and Class Distribution ---")
    print(f"{'Class':<15} {'train':>15} {'valid':>15} {'test':>15} {'TOTAL':>15}")
    print("-" * 78)
    for cid in sorted(CLASS_NAMES):
        cls_name = CLASS_NAMES[cid]
        cls_total = sum(split_summary[s]["class_counts"][cls_name] for s in SPLITS)
        parts = []
        for s in SPLITS:
            c = split_summary[s]["class_counts"][cls_name]
            tot = split_summary[s]["extracted_rois"]
            pct = (100.0 * c / tot) if tot else 0.0
            parts.append(f"{c} ({pct:.1f}%)")
        tot_pct = (100.0 * cls_total / total_rois) if total_rois else 0.0
        parts.append(f"{cls_total} ({tot_pct:.1f}%)")
        print(f"{cid}:{cls_name:<13} {parts[0]:>15} {parts[1]:>15} {parts[2]:>15} {parts[3]:>15}")
    print("-" * 78)
    print(
        f"{'TOTAL ROIs':<15} "
        f"{split_summary['train']['extracted_rois']:>15} "
        f"{split_summary['valid']['extracted_rois']:>15} "
        f"{split_summary['test']['extracted_rois']:>15} "
        f"{total_rois:>15}"
    )
    print(
        f"{'uniq src (all)':<15} "
        f"{split_summary['train']['unique_source_id_all']:>15} "
        f"{split_summary['valid']['unique_source_id_all']:>15} "
        f"{split_summary['test']['unique_source_id_all']:>15} "
        f"{sum(split_summary[s]['unique_source_id_all'] for s in SPLITS):>15}"
    )
    print(
        f"{'uniq src (ROI)':<15} "
        f"{split_summary['train']['unique_source_id_with_roi']:>15} "
        f"{split_summary['valid']['unique_source_id_with_roi']:>15} "
        f"{split_summary['test']['unique_source_id_with_roi']:>15} "
        f"{sum(split_summary[s]['unique_source_id_with_roi'] for s in SPLITS):>15}"
    )
    print(f"Train balanced class weights (N/(K*n_c)): {train_class_weights}")

    print("\n--- 2. Post-Crop Cross-Split Leakage Check (source_image_id) ---")
    for pair, ov in leakage_nonempty.items():
        print(f"  {pair}: {ov} (all images including empty labels: {leakage_all[pair]})")

    print("\n--- 3. Raw Bounding Box Size Statistics (All Clean ROIs) ---")
    print("Note: Values are in Roboflow's 1024x1240 stretched coordinate space.")
    for metric, label, dec in (
        ("orig_w", "orig_w (px)", 1),
        ("orig_h", "orig_h (px)", 1),
        ("orig_area", "orig_area (px^2)", 0),
        ("orig_aspect_ratio", "orig_aspect_ratio (w/h)", 2),
    ):
        print(f"\n[{label}]")
        print(f"  {'Class':<11} {'n':>5} {'min':>9} {'p25':>9} {'median':>9} {'mean':>10} {'p75':>10} {'max':>10}")
        for cls_name in [CLASS_NAMES[c] for c in sorted(CLASS_NAMES)] + ["ALL"]:
            st = stats_all_by_class[cls_name][metric]
            print(
                f"  {cls_name:<11} {st['n']:>5} "
                f"{format_num(st['min'], dec):>9} {format_num(st['p25'], dec):>9} "
                f"{format_num(st['median'], dec):>9} {format_num(st['mean'], dec):>10} "
                f"{format_num(st['p75'], dec):>10} {format_num(st['max'], dec):>10}"
            )

    print("\n--- 4. Cropped Patch Size Summary and Small-Box Counts ---")
    for m in ("crop_w", "crop_h"):
        st = stats_all_by_class["ALL"][m]
        print(
            f"  {m} (px): min={st['min']:.0f} | p25={st['p25']:.1f} | median={st['median']:.1f} | "
            f"mean={st['mean']:.1f} | p75={st['p75']:.1f} | max={st['max']:.0f}"
        )
    print(
        f"  min(orig_w, orig_h) < 32 px: {small_boxes['min_orig_side_lt_32']} | "
        f"< 64 px: {small_boxes['min_orig_side_lt_64']}"
    )
    print(
        f"  min(crop_w, crop_h) < 32 px: {small_boxes['min_crop_side_lt_32']} | "
        f"< 64 px: {small_boxes['min_crop_side_lt_64']}"
    )

    print("=" * 78)

    # Summary JSON with portable relative paths
    summary_payload = {
        "data_dir": to_relative_posix(data_dir, project_root),
        "out_dir": to_relative_posix(out_dir, project_root),
        "metadata_csv": to_relative_posix(args.metadata_csv, project_root),
        "pad_mode": "per_side",
        "pad_ratio": args.pad_ratio,
        "patch_format": ext,
        "excluded_files_matched": matched_excludes,
        "excluded_files_unmatched": unmatched_excludes,
        "skipped_boxes": skipped_boxes,
        "total_images_processed": total_images,
        "total_rois": total_rois,
        "total_clipped_rois": total_clipped,
        "split_summary": split_summary,
        "train_balanced_class_weights": train_class_weights,
        "post_crop_source_id_leakage_nonempty": leakage_nonempty,
        "post_crop_source_id_leakage_all": leakage_all,
        "small_boxes": small_boxes,
        "stats_all_by_class": stats_all_by_class,
        "stats_by_split_class": stats_by_split_class,
        "coordinate_note": "Values computed in Roboflow stretched 1024x1240 pixel coordinates.",
    }
    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Metadata CSV saved: {args.metadata_csv}")
    print(f"Summary JSON saved: {args.save_json}")


if __name__ == "__main__":
    main()