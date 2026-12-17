from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import sys
import time
from typing import Any

try:
    import joblib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageOps
    from skimage.color import rgb2hsv
    from skimage.feature import hog
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.utils.class_weight import compute_class_weight
except ImportError as exc:
    sys.exit(
        f"Missing library ({exc}). Install with:\n"
        "pip install numpy pillow scikit-learn scikit-image matplotlib joblib"
    )

SPLITS = ("train", "valid", "test")
CLASS_IDS = (0, 1, 2)
CLASS_NAMES = {0: "corrosion", 1: "crack", 2: "dent"}
CLASS_LABEL_LIST = [CLASS_NAMES[i] for i in CLASS_IDS]
SHORT_LABELS = ("corr", "crack", "dent")
LETTERBOX_RGB = (114, 114, 114)


def load_metadata(csv_path: Path, project_root: Path) -> dict[str, list[dict[str, Any]]]:
    if not csv_path.is_file():
        sys.exit(f"Metadata CSV not found: {csv_path}")

    by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row["split"]
            if split not in by_split:
                sys.exit(f"Unexpected split name: {split!r}")
            patch_abs = project_root / row["patch_path"]
            if not patch_abs.is_file():
                sys.exit(f"Patch file not found: {patch_abs}")
            by_split[split].append(
                {
                    "patch_path": row["patch_path"],
                    "patch_abs": patch_abs,
                    "source_image_id": row["source_image_id"],
                    "split": split,
                    "class": row["class"],
                    "class_id": int(row["class_id"]),
                    "orig_w": int(row["orig_w"]),
                    "orig_h": int(row["orig_h"]),
                    "orig_area": int(row["orig_area"]),
                    "crop_w": int(row["crop_w"]),
                    "crop_h": int(row["crop_h"]),
                    "image_file": row["image_file"],
                    "box_idx": int(row["box_idx"]),
                }
            )

    for s in SPLITS:
        if not by_split[s]:
            sys.exit(f"'{s}' split is empty!")

    # Final leakage check before cropping/loading
    src_sets = {s: {r["source_image_id"] for r in by_split[s]} for s in SPLITS}
    for a, b in combinations(SPLITS, 2):
        ov = len(src_sets[a] & src_sets[b])
        if ov != 0:
            sys.exit(f"DATA LEAKAGE tespit edildi ({a} vs {b}): {ov} ortak source_image_id!")

    return by_split


def letterbox_rgb_with_mask(
    img: Image.Image,
    size: int = 128,
    fill_rgb: tuple[int, int, int] = LETTERBOX_RGB,
) -> tuple[np.ndarray, np.ndarray]:
    """Place an image into a size x size square while preserving aspect ratio and return a mask outside the padding."""
    w, h = img.size
    scale = min(size / w, size / h)
    new_w = max(1, min(size, int(round(w * scale))))
    new_h = max(1, min(size, int(round(h * scale))))

    resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.BICUBIC
    resized = img.resize((new_w, new_h), resample=resample)

    canvas = Image.new("RGB", (size, size), fill_rgb)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    rgb_01 = np.asarray(canvas, dtype=np.float32) / 255.0
    valid_mask = np.zeros((size, size), dtype=bool)
    valid_mask[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = True
    return rgb_01, valid_mask


def extract_hog_hsv_features(
    rgb_01: np.ndarray,
    valid_mask: np.ndarray,
    hog_orientations: int,
    hog_ppc: int,
    hog_cpb: int,
    h_bins: int,
    s_bins: int,
    v_bins: int,
) -> tuple[np.ndarray, int, int]:
    # HOG over grayscale; neutral-gray letterboxing reduces hard-edge artifacts
    gray = 0.299 * rgb_01[:, :, 0] + 0.587 * rgb_01[:, :, 1] + 0.114 * rgb_01[:, :, 2]
    hog_feat = hog(
        gray,
        orientations=hog_orientations,
        pixels_per_cell=(hog_ppc, hog_ppc),
        cells_per_block=(hog_cpb, hog_cpb),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    # HSV color histograms are calculated only from real patch pixels (excluding padding)
    hsv = rgb2hsv(rgb_01)
    hists = []
    for ch, n_bins in ((0, h_bins), (1, s_bins), (2, v_bins)):
        vals = hsv[:, :, ch][valid_mask]
        hist, _ = np.histogram(vals, bins=n_bins, range=(0.0, 1.0))
        hist = hist.astype(np.float32)
        total = hist.sum()
        if total > 0:
            hist /= total
        hists.append(hist)

    hsv_feat = np.concatenate(hists, axis=0)
    combined = np.concatenate([hog_feat, hsv_feat], axis=0)
    if not np.all(np.isfinite(combined)):
        raise ValueError("Feature vector contains NaN/Inf values!")
    return combined, int(hog_feat.shape[0]), int(hsv_feat.shape[0])


def build_split_features(
    records: list[dict[str, Any]],
    img_size: int,
    hog_orientations: int,
    hog_ppc: int,
    hog_cpb: int,
    h_bins: int,
    s_bins: int,
    v_bins: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    feats: list[np.ndarray] = []
    labels: list[int] = []
    hog_dim = 0
    hsv_dim = 0

    for rec in records:
        with Image.open(rec["patch_abs"]) as im:
            rgb_img = ImageOps.exif_transpose(im).convert("RGB")
            rgb_01, mask = letterbox_rgb_with_mask(rgb_img, size=img_size, fill_rgb=LETTERBOX_RGB)
            vec, hog_dim, hsv_dim = extract_hog_hsv_features(
                rgb_01,
                mask,
                hog_orientations=hog_orientations,
                hog_ppc=hog_ppc,
                hog_cpb=hog_cpb,
                h_bins=h_bins,
                s_bins=s_bins,
                v_bins=v_bins,
            )
            feats.append(vec)
            labels.append(rec["class_id"])

    return np.vstack(feats), np.asarray(labels, dtype=np.int64), hog_dim, hsv_dim


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(CLASS_IDS), average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=list(CLASS_IDS), average="weighted", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(CLASS_IDS), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(CLASS_IDS))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    per_class = {}
    for idx, cid in enumerate(CLASS_IDS):
        cname = CLASS_NAMES[cid]
        per_class[cname] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": [[round(float(v), 4) for v in row] for row in cm_norm],
    }


def save_confusion_matrix_png(
    cm_list: list[list[int]],
    title: str,
    out_path: Path,
) -> None:
    cm = np.asarray(cm_list, dtype=int)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized Recall")

    ax.set_xticks(range(len(CLASS_LABEL_LIST)))
    ax.set_yticks(range(len(CLASS_LABEL_LIST)))
    ax.set_xticklabels(CLASS_LABEL_LIST, fontsize=10)
    ax.set_yticklabels(CLASS_LABEL_LIST, fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=11, pad=10)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            txt_color = "white" if cm_norm[i, j] >= 0.50 else "black"
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=10,
                fontweight="bold",
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def print_metrics_block(label: str, metrics: dict[str, Any]) -> None:
    print(f"\n[{label}]")
    print(
        f"  Accuracy: {metrics['accuracy'] * 100:.2f}% | "
        f"Macro-F1: {metrics['macro_f1']:.4f} | "
        f"Weighted-F1: {metrics['weighted_f1']:.4f}"
    )
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>9}")
    print("  " + "-" * 55)
    for cname in CLASS_LABEL_LIST:
        pc = metrics["per_class"][cname]
        print(
            f"  {cname:<12} {pc['precision']:>10.4f} {pc['recall']:>10.4f} "
            f"{pc['f1']:>10.4f} {pc['support']:>9}"
        )

    print("  Confusion Matrix (rows=true, cols=pred):")
    hdr = "  " + " " * 15 + "".join(f"{'pred:' + s:>11}" for s in SHORT_LABELS) + " | support | recall"
    print(hdr)
    cm = metrics["confusion_matrix"]
    for i, cname in enumerate(CLASS_LABEL_LIST):
        row = cm[i]
        sup = sum(row)
        rec = (100.0 * row[i] / sup) if sup > 0 else 0.0
        print(
            f"  true:{cname:<10}"
            + "".join(f"{v:>11}" for v in row)
            + f" | {sup:>7} | {rec:>5.1f}%"
        )


def to_relative_posix(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HOG + HSV SVM baseline (letterbox 128x128, unweighted vs balanced, valid Macro-F1 selection)."
    )
    parser.add_argument("--metadata-csv", type=Path, default=Path("outputs/roi_metadata.csv"))
    parser.add_argument("--out-json", type=Path, default=Path("outputs/svm_results.json"))
    parser.add_argument("--grid-csv", type=Path, default=Path("outputs/svm_valid_grid.csv"))
    parser.add_argument("--pred-csv", type=Path, default=Path("outputs/svm_test_predictions.csv"))
    parser.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/models"))
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--hog-orientations", type=int, default=9)
    parser.add_argument("--hog-ppc", type=int, default=16, help="HOG pixels_per_cell.")
    parser.add_argument("--hog-cpb", type=int, default=2, help="HOG cells_per_block.")
    parser.add_argument("--h-bins", type=int, default=18)
    parser.add_argument("--s-bins", type=int, default=8)
    parser.add_argument("--v-bins", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-save-models", action="store_true", help="Do not save .joblib model files.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    project_root = Path.cwd()
    by_split = load_metadata(args.metadata_csv, project_root)

    print("=" * 78)
    print("SVM BASELINE (HOG + HSV | 128x128 LETTERBOX)")
    print("=" * 78)
    for s in SPLITS:
        counts = Counter(r["class"] for r in by_split[s])
        print(
            f"  {s:<5}: n={len(by_split[s]):>4} | "
            f"corrosion={counts['corrosion']}, crack={counts['crack']}, dent={counts['dent']}"
        )

    # 1. Feature extraction
    print(
        f"\nExtracting features (size={args.img_size}x{args.img_size}, letterbox={LETTERBOX_RGB}, "
        f"HOG={args.hog_orientations}ori/{args.hog_ppc}ppc/{args.hog_cpb}cpb, "
        f"HSV={args.h_bins}+{args.s_bins}+{args.v_bins} bins [excluding padding])..."
    )
    t_feat = time.perf_counter()
    X_raw: dict[str, np.ndarray] = {}
    y: dict[str, np.ndarray] = {}
    hog_dim = 0
    hsv_dim = 0
    for s in SPLITS:
        X_raw[s], y[s], hog_dim, hsv_dim = build_split_features(
            by_split[s],
            img_size=args.img_size,
            hog_orientations=args.hog_orientations,
            hog_ppc=args.hog_ppc,
            hog_cpb=args.hog_cpb,
            h_bins=args.h_bins,
            s_bins=args.s_bins,
            v_bins=args.v_bins,
        )
        print(f"  [{s.upper()}] matris={X_raw[s].shape}")
    feat_elapsed = time.perf_counter() - t_feat
    print(f"Feature extraction complete: HOG={hog_dim}, HSV={hsv_dim}, total={hog_dim + hsv_dim} ({feat_elapsed:.1f}s)")

    # 2. Fit StandardScaler only on train
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_raw["train"])
    X_valid = scaler.transform(X_raw["valid"])
    X_test = scaler.transform(X_raw["test"])
    y_train, y_valid, y_test = y["train"], y["valid"], y["test"]

    bal_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=np.asarray(CLASS_IDS),
        y=y_train,
    )
    balanced_weights = {CLASS_NAMES[c]: round(float(bal_weights_arr[i]), 4) for i, c in enumerate(CLASS_IDS)}
    print(f"Train balanced class weights (sklearn): {balanced_weights}")

    # 3. Small validation grid (selection based only on VALID Macro-F1)
    param_grid: list[dict[str, Any]] = []
    for c_val in (0.0005, 0.001, 0.01, 0.1, 1.0):
        param_grid.append({"kernel": "linear", "C": c_val, "gamma": None})
    for c_val in (0.5, 1.0, 3.0, 10.0):
        param_grid.append({"kernel": "rbf", "C": c_val, "gamma": "scale"})

    modes = (
        ("unweighted", None),
        ("balanced", "balanced"),
    )

    grid_rows: list[dict[str, Any]] = []
    mode_results: dict[str, dict[str, Any]] = {}
    test_preds_by_mode: dict[str, np.ndarray] = {}

    for mode_name, class_weight in modes:
        print(f"\n--- Validation Search: class_weight={mode_name} ({len(param_grid)} candidates) ---")
        best_score: tuple[float, float, float] | None = None
        best_clf: SVC | None = None
        best_cfg: dict[str, Any] = {}
        best_valid_metrics: dict[str, Any] = {}
        best_train_metrics: dict[str, Any] = {}
        best_n_sv = 0

        for idx, cfg in enumerate(param_grid, start=1):
            t_fit = time.perf_counter()
            svc_kwargs: dict[str, Any] = {
                "kernel": cfg["kernel"],
                "C": cfg["C"],
                "class_weight": class_weight,
                "cache_size": 500,
                "random_state": args.seed,
            }
            if cfg["kernel"] == "rbf":
                svc_kwargs["gamma"] = cfg["gamma"]

            clf = SVC(**svc_kwargs)
            clf.fit(X_train, y_train)
            fit_sec = time.perf_counter() - t_fit

            valid_pred = clf.predict(X_valid)
            val_acc = float(accuracy_score(y_valid, valid_pred))
            val_mf1 = float(f1_score(y_valid, valid_pred, labels=list(CLASS_IDS), average="macro", zero_division=0))
            _, val_rec, _, _ = precision_recall_fscore_support(
                y_valid, valid_pred, labels=list(CLASS_IDS), zero_division=0
            )
            n_sv = int(clf.n_support_.sum())

            row = {
                "mode": mode_name,
                "kernel": cfg["kernel"],
                "C": cfg["C"],
                "gamma": cfg["gamma"] if cfg["gamma"] is not None else "-",
                "valid_accuracy": round(val_acc, 4),
                "valid_macro_f1": round(val_mf1, 4),
                "valid_recall_corrosion": round(float(val_rec[0]), 4),
                "valid_recall_crack": round(float(val_rec[1]), 4),
                "valid_recall_dent": round(float(val_rec[2]), 4),
                "n_support_vectors": n_sv,
                "fit_seconds": round(fit_sec, 2),
            }
            grid_rows.append(row)
            print(
                f"  [{idx:02d}/{len(param_grid):02d}] kernel={cfg['kernel']:<6} C={cfg['C']:<6} "
                f"| valid_acc={val_acc*100:5.2f}% | valid_macroF1={val_mf1:.4f} "
                f"| rec(c/cr/d)={val_rec[0]:.2f}/{val_rec[1]:.2f}/{val_rec[2]:.2f} | SV={n_sv} ({fit_sec:.1f}s)"
            )

            # Tie-breaker: higher valid Macro-F1 -> higher valid Accuracy -> smaller C
            score_key = (val_mf1, val_acc, -float(cfg["C"]))
            if best_score is None or score_key > best_score:
                best_score = score_key
                best_clf = clf
                best_cfg = dict(cfg)
                best_n_sv = n_sv
                best_valid_metrics = compute_metrics(y_valid, valid_pred)
                best_train_metrics = compute_metrics(y_train, clf.predict(X_train))

        assert best_clf is not None
        # Evaluate TEST only once with the winner selected through VALID
        test_pred = best_clf.predict(X_test)
        test_preds_by_mode[mode_name] = test_pred
        test_metrics = compute_metrics(y_test, test_pred)

        # Confusion matrix images
        valid_cm_path = args.fig_dir / f"svm_{mode_name}_valid_cm.png"
        test_cm_path = args.fig_dir / f"svm_{mode_name}_test_cm.png"
        cfg_tag = f"{best_cfg['kernel']}, C={best_cfg['C']}"
        save_confusion_matrix_png(
            best_valid_metrics["confusion_matrix"],
            f"SVM ({mode_name}: {cfg_tag}) — VALID\n"
            f"Acc: {best_valid_metrics['accuracy']*100:.2f}% | Macro-F1: {best_valid_metrics['macro_f1']:.4f}",
            valid_cm_path,
        )
        save_confusion_matrix_png(
            test_metrics["confusion_matrix"],
            f"SVM ({mode_name}: {cfg_tag}) — TEST\n"
            f"Acc: {test_metrics['accuracy']*100:.2f}% | Macro-F1: {test_metrics['macro_f1']:.4f}",
            test_cm_path,
        )

        model_rel = None
        model_mb = None
        if not args.no_save_models:
            args.model_dir.mkdir(parents=True, exist_ok=True)
            model_path = args.model_dir / f"svm_{mode_name}.joblib"
            joblib.dump(
                {
                    "scaler": scaler,
                    "model": best_clf,
                    "mode": mode_name,
                    "best_config": best_cfg,
                    "feature_config": {
                        "img_size": args.img_size,
                        "letterbox_rgb": list(LETTERBOX_RGB),
                        "hog_orientations": args.hog_orientations,
                        "hog_ppc": args.hog_ppc,
                        "hog_cpb": args.hog_cpb,
                        "h_bins": args.h_bins,
                        "s_bins": args.s_bins,
                        "v_bins": args.v_bins,
                        "hsv_exclude_padding": True,
                    },
                    "class_names": CLASS_NAMES,
                },
                model_path,
            )
            model_rel = to_relative_posix(model_path, project_root)
            model_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

        mode_results[mode_name] = {
            "class_weight": mode_name,
            "best_config": best_cfg,
            "n_support_vectors": best_n_sv,
            "train_metrics": best_train_metrics,
            "valid_metrics": best_valid_metrics,
            "test_metrics": test_metrics,
            "figures": {
                "valid_cm": to_relative_posix(valid_cm_path, project_root),
                "test_cm": to_relative_posix(test_cm_path, project_root),
            },
            "model_file": model_rel,
            "model_size_mb": model_mb,
        }

    # Overall winner selection (based only on VALID Macro-F1)
    winner_mode = max(
        ("unweighted", "balanced"),
        key=lambda m: (
            mode_results[m]["valid_metrics"]["macro_f1"],
            mode_results[m]["valid_metrics"]["accuracy"],
        ),
    )

    # 4. Save CSV / JSON outputs
    args.grid_csv.parent.mkdir(parents=True, exist_ok=True)
    grid_fields = list(grid_rows[0].keys())
    with args.grid_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=grid_fields)
        writer.writeheader()
        for r in sorted(grid_rows, key=lambda x: (x["mode"], -x["valid_macro_f1"], -x["valid_accuracy"])):
            writer.writerow(r)

    args.pred_csv.parent.mkdir(parents=True, exist_ok=True)
    pred_fields = [
        "patch_path",
        "source_image_id",
        "image_file",
        "box_idx",
        "true_class_id",
        "true_class",
        "pred_unweighted",
        "correct_unweighted",
        "pred_balanced",
        "correct_balanced",
        "orig_w",
        "orig_h",
        "orig_area",
        "crop_w",
        "crop_h",
    ]
    with args.pred_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pred_fields)
        writer.writeheader()
        for i, rec in enumerate(by_split["test"]):
            pu = int(test_preds_by_mode["unweighted"][i])
            pb = int(test_preds_by_mode["balanced"][i])
            gt = rec["class_id"]
            writer.writerow(
                {
                    "patch_path": rec["patch_path"],
                    "source_image_id": rec["source_image_id"],
                    "image_file": rec["image_file"],
                    "box_idx": rec["box_idx"],
                    "true_class_id": gt,
                    "true_class": CLASS_NAMES[gt],
                    "pred_unweighted": CLASS_NAMES[pu],
                    "correct_unweighted": int(pu == gt),
                    "pred_balanced": CLASS_NAMES[pb],
                    "correct_balanced": int(pb == gt),
                    "orig_w": rec["orig_w"],
                    "orig_h": rec["orig_h"],
                    "orig_area": rec["orig_area"],
                    "crop_w": rec["crop_w"],
                    "crop_h": rec["crop_h"],
                }
            )

    total_elapsed = time.perf_counter() - t_start

    # --- Terminal Summary ---
    print("\n" + "=" * 78)
    print("SVM BASELINE RESULT SUMMARY (Selected Using VALID Macro-F1 Only)")
    print("=" * 78)
    print(f"{'Mode':<12} {'Best Model':<18} {'Val Acc':>9} {'Val mF1':>9} {'Test Acc':>10} {'Test mF1':>10} {'Test c/cr/d Rec':>18}")
    print("-" * 78)
    for m in ("unweighted", "balanced"):
        res = mode_results[m]
        bc = res["best_config"]
        vm = res["valid_metrics"]
        tm = res["test_metrics"]
        recs = (
            f"{tm['per_class']['corrosion']['recall']*100:4.1f}/"
            f"{tm['per_class']['crack']['recall']*100:4.1f}/"
            f"{tm['per_class']['dent']['recall']*100:4.1f}%"
        )
        mark = " *" if m == winner_mode else ""
        print(
            f"{m + mark:<12} {bc['kernel'] + ' C=' + str(bc['C']):<18} "
            f"{vm['accuracy']*100:>8.2f}% {vm['macro_f1']:>9.4f} "
            f"{tm['accuracy']*100:>9.2f}% {tm['macro_f1']:>10.4f} {recs:>18}"
        )
    print("(* Overall best SVM configuration selected by VALID Macro-F1)")

    for m in ("unweighted", "balanced"):
        res = mode_results[m]
        bc = res["best_config"]
        print("\n" + "-" * 78)
        print(
            f"MOD: {m.upper()} | kernel={bc['kernel']}, C={bc['C']}, "
            f"gamma={bc['gamma'] if bc['gamma'] is not None else '-'}, SV={res['n_support_vectors']}"
        )
        print(f"  Train Accuracy: {res['train_metrics']['accuracy']*100:.2f}% | Train Macro-F1: {res['train_metrics']['macro_f1']:.4f}")
        print_metrics_block(f"{m.upper()} — VALID (n={len(y_valid)})", res["valid_metrics"])
        print_metrics_block(f"{m.upper()} — TEST (n={len(y_test)})", res["test_metrics"])

    print("\n" + "=" * 78)
    print(f"Total time: {total_elapsed:.1f}s")

    payload = {
        "metadata_csv": to_relative_posix(args.metadata_csv, project_root),
        "split_counts": {s: len(by_split[s]) for s in SPLITS},
        "feature_config": {
            "img_size": args.img_size,
            "resize_mode": "letterbox",
            "letterbox_rgb": list(LETTERBOX_RGB),
            "hog_orientations": args.hog_orientations,
            "hog_pixels_per_cell": args.hog_ppc,
            "hog_cells_per_block": args.hog_cpb,
            "hog_dim": hog_dim,
            "hsv_bins": {"h": args.h_bins, "s": args.s_bins, "v": args.v_bins},
            "hsv_exclude_padding": True,
            "hsv_dim": hsv_dim,
            "total_dim": hog_dim + hsv_dim,
            "scaler": "StandardScaler (fit on train only)",
        },
        "train_balanced_class_weights": balanced_weights,
        "selection_criterion": "valid_macro_f1 (tie-breaker: valid_accuracy, smaller C)",
        "winner_mode_by_valid": winner_mode,
        "modes": mode_results,
        "runtime_seconds": round(total_elapsed, 2),
        "feature_extraction_seconds": round(feat_elapsed, 2),
        "grid_csv": to_relative_posix(args.grid_csv, project_root),
        "test_predictions_csv": to_relative_posix(args.pred_csv, project_root),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"JSON results:        {args.out_json}")
    print(f"Valid grid CSV:      {args.grid_csv}")
    print(f"Test prediction CSV: {args.pred_csv}")
    print(f"Plots (CM PNG):      {args.fig_dir}")
    if not args.no_save_models:
        sizes = ", ".join(
            f"{m}={mode_results[m]['model_size_mb']} MB" for m in ("unweighted", "balanced")
        )
        print(f"Model files:         {args.model_dir} ({sizes})")


if __name__ == "__main__":
    main()