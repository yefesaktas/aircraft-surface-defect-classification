from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from typing import Any

try:
    from PIL import Image, ImageOps
except ImportError:
    sys.exit("Pillow is not installed. Install it with: pip install pillow")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "corrosion", 1: "crack", 2: "dent"}
RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def extract_source_id(filename: str) -> str:
    marker = ".rf."
    if marker in filename:
        return filename.split(marker, 1)[0]
    return Path(filename).stem


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_label(label_path: Path) -> dict[str, Any]:
    if not label_path.exists():
        return {"exists": False, "lines": [], "sorted_lines": [], "class_counts": {}}
    raw_lines = label_path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [" ".join(ln.split()) for ln in raw_lines if ln.strip()]
    counts: Counter[str] = Counter()
    for ln in lines:
        cid = int(ln.split()[0])
        counts[CLASS_NAMES.get(cid, str(cid))] += 1
    return {
        "exists": True,
        "lines": lines,
        "sorted_lines": sorted(lines),
        "class_counts": dict(sorted(counts.items())),
    }


def compute_dhash(img: Image.Image) -> int:
    small = img.convert("L").resize((9, 8), RESAMPLE_BILINEAR)
    pixels = list(small.getdata())
    bits = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            bits = (bits << 1) | (1 if pixels[row + x] > pixels[row + x + 1] else 0)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def compute_gray_32(img: Image.Image) -> list[int]:
    return list(img.convert("L").resize((32, 32), RESAMPLE_BILINEAR).getdata())


def compute_mae(a: list[int], b: list[int]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def load_image_features(path: Path) -> dict[str, Any]:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        variants = {
            "orig": img,
            "hflip": ImageOps.mirror(img),
            "vflip": ImageOps.flip(img),
            "hvflip": ImageOps.flip(ImageOps.mirror(img)),
        }
        return {
            "dhash_orig": compute_dhash(img),
            "dhash_variants": {name: compute_dhash(v) for name, v in variants.items()},
            "gray32_orig": compute_gray_32(img),
            "gray32_variants": {name: compute_gray_32(v) for name, v in variants.items()},
        }


def compare_labels(lbl_a: dict[str, Any], lbl_b: dict[str, Any]) -> str:
    if not lbl_a["exists"] or not lbl_b["exists"]:
        return "MISSING_LABEL"
    if lbl_a["lines"] == lbl_b["lines"]:
        return "EXACT_SAME"
    if lbl_a["sorted_lines"] == lbl_b["sorted_lines"]:
        return "SAME_LINES_DIFF_ORDER"
    return "DIFFERENT"


def compare_images(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> dict[str, Any]:
    dh_orig = hamming_distance(feat_a["dhash_orig"], feat_b["dhash_orig"])
    mae_orig = compute_mae(feat_a["gray32_orig"], feat_b["gray32_orig"])

    best_dh = dh_orig
    best_dh_var = "orig"
    for var_name, dh_b in feat_b["dhash_variants"].items():
        dist = hamming_distance(feat_a["dhash_orig"], dh_b)
        if dist < best_dh:
            best_dh = dist
            best_dh_var = var_name

    best_mae = mae_orig
    best_mae_var = "orig"
    for var_name, g_b in feat_b["gray32_variants"].items():
        val = compute_mae(feat_a["gray32_orig"], g_b)
        if val < best_mae:
            best_mae = val
            best_mae_var = var_name

    return {
        "dhash_dist_orig": dh_orig,
        "dhash_dist_min": best_dh,
        "dhash_min_variant": best_dh_var,
        "mae_orig": round(mae_orig, 2),
        "mae_min": round(best_mae, 2),
        "mae_min_variant": best_mae_var,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Checks exact SHA-256 copies and repeated .rf. source names within the test split."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset"),
        help="Dataset root directory (default: dataset)",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=Path("outputs/test_duplicate_check.json"),
        help="Path for the detailed JSON output.",
    )
    args = parser.parse_args()

    test_dir = args.data_dir.resolve() / "test"
    images_dir = test_dir / "images"
    labels_dir = test_dir / "labels"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        sys.exit(f"test/images or test/labels not found: {test_dir}")

    records: dict[str, dict[str, Any]] = {}
    by_hash: dict[str, list[str]] = defaultdict(list)
    by_source: dict[str, list[str]] = defaultdict(list)

    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        name = img_path.name
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        file_hash = sha256_file(img_path)
        src_id = extract_source_id(name)
        lbl = read_label(lbl_path)
        records[name] = {
            "name": name,
            "image_path": str(img_path),
            "label_path": str(lbl_path),
            "sha256": file_hash,
            "source_id": src_id,
            "label": lbl,
        }
        by_hash[file_hash].append(name)
        by_source[src_id].append(name)

    exact_groups = [names for names in by_hash.values() if len(names) > 1]
    repeated_src_groups = {
        src_id: names for src_id, names in sorted(by_source.items()) if len(names) > 1
    }

    print("=" * 72)
    print("TEST SET DUPLICATE AND REPEAT SOURCE INSPECTION REPORT")
    print("=" * 72)

    # --- Section 1: Exact SHA-256 duplicates ---
    print(f"\n--- 1. Exact SHA-256 Duplicate Groups ({len(exact_groups)} groups) ---")
    exact_report: list[dict[str, Any]] = []
    for gi, names in enumerate(exact_groups, start=1):
        first = records[names[0]]
        print(f"\n[SHA-256 Group {gi}] sha256={first['sha256'][:16]}... | count={len(names)}")
        for n in names:
            rec = records[n]
            cnt = len(rec["label"]["lines"])
            cls_info = rec["label"]["class_counts"] if cnt else "(empty label)"
            print(f"  - {n}")
            print(f"    source_id={rec['source_id']} | boxes={cnt} | classes={cls_info}")
            print(f"    image={rec['image_path']}")

        pair_label_results = []
        for a, b in combinations(names, 2):
            status = compare_labels(records[a]["label"], records[b]["label"])
            pair_label_results.append({"a": a, "b": b, "label_status": status})
            print(f"  Label comparison ({a[-12:]} vs {b[-12:]}): {status}")
            if status == "DIFFERENT":
                print(f"    A lines ({len(records[a]['label']['lines'])}): {records[a]['label']['lines']}")
                print(f"    B lines ({len(records[b]['label']['lines'])}): {records[b]['label']['lines']}")

        exact_report.append(
            {
                "sha256": first["sha256"],
                "files": names,
                "source_ids": [records[n]["source_id"] for n in names],
                "box_counts": {n: len(records[n]["label"]["lines"]) for n in names},
                "class_counts": {n: records[n]["label"]["class_counts"] for n in names},
                "pair_label_results": pair_label_results,
            }
        )

    # --- Section 2: Repeated source_id groups ---
    print(f"\n--- 2. Repeated .rf. Source Groups ({len(repeated_src_groups)} groups) ---")
    src_report: list[dict[str, Any]] = []
    for src_id, names in repeated_src_groups.items():
        print(f"\n[Source ID: '{src_id}'] count={len(names)}")
        feats = {}
        for i, n in enumerate(names, start=1):
            rec = records[n]
            cnt = len(rec["label"]["lines"])
            cls_info = rec["label"]["class_counts"] if cnt else "(empty label)"
            feats[n] = load_image_features(Path(rec["image_path"]))
            print(
                f"  ({i}) {n}\n"
                f"      sha256={rec['sha256'][:12]} | boxes={cnt} | classes={cls_info}\n"
                f"      image={rec['image_path']}"
            )

        print("  Pairwise similarity (dHash<=10 or MAE<=15 may indicate the same or a very similar scene):")
        pairs_out = []
        for (i, a), (j, b) in combinations(list(enumerate(names, start=1)), 2):
            same_sha = records[a]["sha256"] == records[b]["sha256"]
            lbl_status = compare_labels(records[a]["label"], records[b]["label"])
            sim = compare_images(feats[a], feats[b])
            print(
                f"    ({i}) vs ({j}): same_sha256={same_sha} | label={lbl_status} | "
                f"dHash(orig/min)={sim['dhash_dist_orig']}/{sim['dhash_dist_min']} ({sim['dhash_min_variant']}) | "
                f"MAE(orig/min)={sim['mae_orig']}/{sim['mae_min']} ({sim['mae_min_variant']})"
            )
            pairs_out.append(
                {
                    "a": a,
                    "b": b,
                    "same_sha256": same_sha,
                    "label_status": lbl_status,
                    **sim,
                }
            )

        src_report.append({"source_id": src_id, "files": names, "pairs": pairs_out})

    print("\n" + "=" * 72)
    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(
        json.dumps(
            {
                "data_dir": str(args.data_dir.resolve()),
                "exact_sha256_groups": exact_report,
                "repeated_source_id_groups": src_report,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"JSON report saved: {args.save_json}")


if __name__ == "__main__":
    main()