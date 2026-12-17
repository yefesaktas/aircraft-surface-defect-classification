from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is not installed. Install it with: pip install pillow")

SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_CLASSES = {0: "corrosion", 1: "crack", 2: "dent"}
EPS = 1e-6


def load_class_names(data_dir: Path) -> dict[int, str]:
    """Read class names from data.yaml, or return the defaults when unavailable."""
    yaml_path = data_dir / "data.yaml"
    if not yaml_path.exists():
        return dict(DEFAULT_CLASSES)

    try:
        import yaml  # type: ignore

        with yaml_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        names = data.get("names")
        if isinstance(names, list):
            return {idx: str(name) for idx, name in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
    except Exception:
        pass

    return dict(DEFAULT_CLASSES)


def extract_source_id(filename: str) -> tuple[str, bool]:
    """Extract the root image name before the Roboflow '.rf.' marker."""
    marker = ".rf."
    if marker in filename:
        return filename.split(marker, 1)[0], True
    return Path(filename).stem, False


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_split(
    split_dir: Path,
    split_name: str,
    class_names: dict[int, str],
) -> tuple[dict[str, Any], set[str], dict[str, list[str]]]:
    """Collect validation metrics for a single split (train/valid/test)."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Missing 'images' or 'labels' directory under '{split_name}': {split_dir}"
        )

    img_by_stem: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            img_by_stem[p.stem].append(p)

    lbl_by_stem: dict[str, Path] = {}
    for p in sorted(labels_dir.iterdir()):
        if p.is_file() and p.suffix.lower() == ".txt":
            lbl_by_stem[p.stem] = p

    img_stems = set(img_by_stem.keys())
    lbl_stems = set(lbl_by_stem.keys())

    duplicate_img_stems = [s for s, paths in img_by_stem.items() if len(paths) > 1]
    missing_labels = sorted(img_stems - lbl_stems)
    orphan_labels = sorted(lbl_stems - img_stems)

    # Check image integrity, dimensions, color mode, .rf. source root, and SHA-256 digest
    corrupt_images: list[dict[str, str]] = []
    size_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    rf_marked_count = 0
    sample_filenames: list[str] = []
    hash_to_files: dict[str, list[str]] = defaultdict(list)

    all_images = [p for paths in img_by_stem.values() for p in paths]
    for idx, img_path in enumerate(all_images):
        if idx < 3:
            sample_filenames.append(img_path.name)

        src_id, has_rf = extract_source_id(img_path.name)
        source_counts[src_id] += 1
        if has_rf:
            rf_marked_count += 1

        try:
            with Image.open(img_path) as img:
                img.load()
                size_counts[f"{img.width}x{img.height}"] += 1
                mode_counts[img.mode] += 1
            file_hash = sha256_file(img_path)
            hash_to_files[file_hash].append(img_path.name)
        except Exception as exc:
            corrupt_images.append({"file": img_path.name, "error": str(exc)})

    within_split_exact_dups = sum(
        len(files) - 1 for files in hash_to_files.values() if len(files) > 1
    )

    # Check label files
    empty_labels: list[str] = []
    format_counts: Counter[str] = Counter()
    class_counts: Counter[int] = Counter()
    objects_per_image: Counter[int] = Counter()
    multiclass_images = 0
    out_of_range_coords = 0
    degenerate_boxes = 0
    border_overflow_boxes = 0
    duplicate_lines_count = 0
    malformed_samples: list[dict[str, Any]] = []
    unexpected_classes: Counter[int] = Counter()
    total_annotations = 0

    for stem in sorted(lbl_stems):
        lbl_path = lbl_by_stem[stem]
        lines = [
            ln.strip()
            for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        ]

        if not lines:
            empty_labels.append(lbl_path.name)
            objects_per_image[0] += 1
            continue

        seen_lines: set[str] = set()
        img_classes: set[int] = set()
        img_valid_objs = 0

        for line_no, line in enumerate(lines, start=1):
            if line in seen_lines:
                duplicate_lines_count += 1
            seen_lines.add(line)

            parts = line.split()
            try:
                cid = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except (ValueError, IndexError):
                format_counts["malformed"] += 1
                if len(malformed_samples) < 5:
                    malformed_samples.append(
                        {"file": lbl_path.name, "line": line_no, "content": line[:120]}
                    )
                continue

            if cid not in class_names:
                unexpected_classes[cid] += 1

            if len(parts) == 5:
                format_counts["bbox"] += 1
                cx, cy, w, h = coords
                if not (
                    -EPS <= cx <= 1 + EPS
                    and -EPS <= cy <= 1 + EPS
                    and -EPS <= w <= 1 + EPS
                    and -EPS <= h <= 1 + EPS
                ):
                    out_of_range_coords += 1
                if w <= 0 or h <= 0:
                    degenerate_boxes += 1
                if (
                    cx - w / 2 < -EPS
                    or cy - h / 2 < -EPS
                    or cx + w / 2 > 1 + EPS
                    or cy + h / 2 > 1 + EPS
                ):
                    border_overflow_boxes += 1

            elif len(parts) >= 7 and len(parts) % 2 == 1:
                format_counts["polygon"] += 1
                if any(v < -EPS or v > 1 + EPS for v in coords):
                    out_of_range_coords += 1
            else:
                format_counts["malformed"] += 1
                if len(malformed_samples) < 5:
                    malformed_samples.append(
                        {"file": lbl_path.name, "line": line_no, "content": line[:120]}
                    )
                continue

            class_counts[cid] += 1
            img_classes.add(cid)
            img_valid_objs += 1
            total_annotations += 1

        objects_per_image[img_valid_objs] += 1
        if len(img_classes) > 1:
            multiclass_images += 1

    multiplicity_dist = dict(sorted(Counter(source_counts.values()).items()))
    class_dist_named = {
        f"{cid}:{class_names.get(cid, 'UNKNOWN')}": count
        for cid, count in sorted(class_counts.items())
    }

    summary: dict[str, Any] = {
        "split": split_name,
        "image_count": len(all_images),
        "label_count": len(lbl_by_stem),
        "duplicate_image_stems": duplicate_img_stems,
        "missing_labels_count": len(missing_labels),
        "missing_labels_sample": missing_labels[:5],
        "orphan_labels_count": len(orphan_labels),
        "orphan_labels_sample": orphan_labels[:5],
        "corrupt_images_count": len(corrupt_images),
        "corrupt_images_sample": corrupt_images[:5],
        "image_sizes": dict(size_counts.most_common(10)),
        "image_modes": dict(mode_counts),
        "rf_marked_images": rf_marked_count,
        "unique_source_ids": len(source_counts),
        "source_id_multiplicity": multiplicity_dist,
        "within_split_exact_image_duplicates": within_split_exact_dups,
        "sample_filenames": sample_filenames,
        "empty_labels_count": len(empty_labels),
        "empty_labels_sample": empty_labels[:5],
        "total_annotations": total_annotations,
        "format_counts": dict(format_counts),
        "class_distribution": class_dist_named,
        "unexpected_classes": dict(unexpected_classes),
        "objects_per_image_dist": dict(sorted(objects_per_image.items())),
        "multiclass_images": multiclass_images,
        "out_of_range_coords": out_of_range_coords,
        "degenerate_boxes": degenerate_boxes,
        "border_overflow_boxes": border_overflow_boxes,
        "duplicate_annotation_lines": duplicate_lines_count,
        "malformed_samples": malformed_samples,
    }

    return summary, set(source_counts.keys()), hash_to_files


def check_cross_split_leakage(
    source_sets: dict[str, set[str]],
    hash_maps: dict[str, dict[str, list[str]]],
) -> dict[str, Any]:
    """Check source filenames (before .rf.) and SHA-256 overlaps between splits."""
    pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
    id_overlaps: dict[str, dict[str, Any]] = {}
    hash_overlaps: dict[str, dict[str, Any]] = {}

    for a, b in pairs:
        common_ids = sorted(source_sets[a] & source_sets[b])
        id_overlaps[f"{a}_vs_{b}"] = {
            "count": len(common_ids),
            "sample": common_ids[:5],
        }

        common_hashes = sorted(set(hash_maps[a].keys()) & set(hash_maps[b].keys()))
        hash_examples = [
            {"sha256_prefix": h[:12], a: hash_maps[a][h][0], b: hash_maps[b][h][0]}
            for h in common_hashes[:5]
        ]
        hash_overlaps[f"{a}_vs_{b}"] = {
            "count": len(common_hashes),
            "sample": hash_examples,
        }

    return {"source_id_overlaps": id_overlaps, "sha256_overlaps": hash_overlaps}


def print_report(
    class_names: dict[int, str],
    split_summaries: dict[str, dict[str, Any]],
    leakage: dict[str, Any],
) -> None:
    """Write the validation results in a readable format to the terminal."""
    total_images = sum(s["image_count"] for s in split_summaries.values())
    total_sources = sum(s["unique_source_ids"] for s in split_summaries.values())
    total_annots = sum(s["total_annotations"] for s in split_summaries.values())

    print("=" * 72)
    print("DATASET VALIDATION REPORT")
    print("=" * 72)
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Total images: {total_images} | Total unique source_id (across splits): {total_sources}")
    print(f"Total annotations (raw expected ROI count): {total_annots}")

    print("\n--- 1. Per-Split General Summary ---")
    for sp in SPLITS:
        s = split_summaries[sp]
        img_pct = (100.0 * s["image_count"] / total_images) if total_images else 0.0
        src_pct = (100.0 * s["unique_source_ids"] / total_sources) if total_sources else 0.0
        print(
            f"\n[{sp.upper()}] images: {s['image_count']} ({img_pct:.1f}%) | "
            f"label files: {s['label_count']} | total boxes/objects: {s['total_annotations']}"
        )
        print(
            f"  Missing labels: {s['missing_labels_count']} | "
            f"Orphan labels: {s['orphan_labels_count']} | "
            f"Empty .txt: {s['empty_labels_count']} | "
            f"Corrupt images: {s['corrupt_images_count']}"
        )
        print(
            f"  Duplicate stems with multiple extensions: {len(s['duplicate_image_stems'])} | "
            f"Within-split exact duplicates (SHA-256): {s['within_split_exact_image_duplicates']}"
        )
        print(f"  Resolutions: {s['image_sizes']} | Color modes: {s['image_modes']}")
        print(
            f"  .rf.-marked images: {s['rf_marked_images']} | "
            f"Unique source_id: {s['unique_source_ids']} ({src_pct:.1f}%) | "
            f"Multiplicity distribution (count -> source count): {s['source_id_multiplicity']}"
        )
        print(f"  Sample filenames: {s['sample_filenames']}")

    print("\n--- 2. Label Format and Quality Checks ---")
    for sp in SPLITS:
        s = split_summaries[sp]
        print(
            f"[{sp.upper()}] format: {s['format_counts']} | "
            f"out-of-range class ID: {s['unexpected_classes']}"
        )
        print(
            f"  Coordinates outside [0,1]: {s['out_of_range_coords']} | "
            f"boxes with w/h<=0: {s['degenerate_boxes']} | "
            f"border overflow bbox: {s['border_overflow_boxes']} | "
            f"duplicate lines: {s['duplicate_annotation_lines']}"
        )
        print(
            f"  Images with multiple classes: {s['multiclass_images']} | "
            f"Objects per image distribution: {s['objects_per_image_dist']}"
        )
        if s["malformed_samples"]:
            print(f"  Malformed line samples: {s['malformed_samples']}")

    print("\n--- 3. Raw Class Distribution (Per Split) ---")
    header = f"{'Class':<16} {'train':>10} {'valid':>10} {'test':>10} {'TOTAL':>10}"
    print(header)
    print("-" * len(header))
    all_keys = sorted(
        {k for s in split_summaries.values() for k in s["class_distribution"].keys()}
    )
    for k in all_keys:
        tr = split_summaries["train"]["class_distribution"].get(k, 0)
        va = split_summaries["valid"]["class_distribution"].get(k, 0)
        te = split_summaries["test"]["class_distribution"].get(k, 0)
        print(f"{k:<16} {tr:>10} {va:>10} {te:>10} {tr + va + te:>10}")

    print("\n--- 4. Cross-Split Data Leakage Check ---")
    print("Source ID overlaps (root before .rf.):")
    for pair, info in leakage["source_id_overlaps"].items():
        print(f"  {pair}: {info['count']}" + (f" | samples: {info['sample']}" if info["count"] else ""))

    print("Exact duplicate file overlaps (SHA-256):")
    for pair, info in leakage["sha256_overlaps"].items():
        print(f"  {pair}: {info['count']}" + (f" | samples: {info['sample']}" if info["count"] else ""))

    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validates a Roboflow YOLOv8 aircraft surface defect dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root directory containing train/, valid/, test/, and data.yaml (default: data)",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path where the detailed JSON report will be saved.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        sys.exit(f"Dataset directory not found: {data_dir}")

    class_names = load_class_names(data_dir)
    split_summaries: dict[str, dict[str, Any]] = {}
    source_sets: dict[str, set[str]] = {}
    hash_maps: dict[str, dict[str, list[str]]] = {}

    for sp in SPLITS:
        summary, src_set, h_map = inspect_split(data_dir / sp, sp, class_names)
        split_summaries[sp] = summary
        source_sets[sp] = src_set
        hash_maps[sp] = h_map

    leakage = check_cross_split_leakage(source_sets, hash_maps)
    print_report(class_names, split_summaries, leakage)

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "data_dir": str(data_dir),
            "classes": class_names,
            "splits": split_summaries,
            "leakage": leakage,
        }
        args.save_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"JSON report saved: {args.save_json}")


if __name__ == "__main__":
    main()