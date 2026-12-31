"""
Evaluate an ONNX detector on a YOLO-format labeled split.

Writes a hardware- and software-tagged JSON file. Synthetic smoke data is
labeled `not_for_production` and must not be published as real-world mAP.

Usage:
    python -m training.evaluate --model models/demo.onnx --data-root data --split val
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import onnxruntime as ort
import psutil

from edge.config import REPO_ROOT, resolve_class_names
from edge.inference import ONNXInferenceEngine
from edge.model_manifest import sha256_file
from scripts.test_data import DATASET_NOTE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SCHEMA = "edgeai-sentinel.eval.v1"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png"}
COCO_IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * index, 2) for index in range(10))
SYNTHETIC_MARKERS = ("synthetic", "smoke")


def xywhn_to_xyxy(
    xc: float,
    yc: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Convert a normalized YOLO box to pixel xyxy."""
    x1 = (xc - width / 2.0) * image_width
    y1 = (yc - height / 2.0) * image_height
    x2 = (xc + width / 2.0) * image_width
    y2 = (yc + height / 2.0) * image_height
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Intersection-over-union of two xyxy boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def parse_yolo_label(
    path: Path, image_width: int, image_height: int
) -> list[tuple[int, np.ndarray]]:
    """Parse a YOLO txt label into (class_id, xyxy) boxes."""
    text = path.read_text().strip()
    if not text:
        return []
    boxes: list[tuple[int, np.ndarray]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Expected YOLO 'class cx cy w h' in {path}, got: {line!r}")
        class_id = int(float(parts[0]))
        xc, yc, width, height = (float(part) for part in parts[1:])
        boxes.append((class_id, xywhn_to_xyxy(xc, yc, width, height, image_width, image_height)))
    return boxes


def list_split_pairs(data_root: Path, split: str) -> list[tuple[Path, Path]]:
    """Return (image, label) pairs for a YOLO split, failing if labels are missing."""
    images_dir = data_root / split / "images"
    labels_dir = data_root / split / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"No images directory at {images_dir}. Generate the synthetic smoke set with: "
            "python scripts/test_data.py"
        )
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label for {image_path}: {label_path}")
        pairs.append((image_path, label_path))
    if not pairs:
        raise FileNotFoundError(
            f"No labeled images under {images_dir}. Generate the synthetic smoke set with: "
            "python scripts/test_data.py"
        )
    return pairs


def match_class(
    ground_truth: Sequence[np.ndarray],
    predictions: Sequence[tuple[float, np.ndarray]],
    iou_threshold: float,
) -> tuple[list[bool], list[float]]:
    """Greedy score-sorted matching of predictions to unmatched ground-truth boxes."""
    used = [False] * len(ground_truth)
    ordered = sorted(predictions, key=lambda item: item[0], reverse=True)
    matches: list[bool] = []
    scores: list[float] = []
    for score, box in ordered:
        best_iou = 0.0
        best_index = -1
        for index, gt_box in enumerate(ground_truth):
            if used[index]:
                continue
            iou = box_iou(box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_index = index
        hit = best_index >= 0 and best_iou >= iou_threshold
        if hit:
            used[best_index] = True
        matches.append(hit)
        scores.append(score)
    return matches, scores


def average_precision(matches: Sequence[bool], scores: Sequence[float], n_gt: int) -> float:
    """COCO-style 101-point interpolated average precision."""
    if n_gt <= 0:
        return 1.0 if len(matches) == 0 else 0.0
    if not matches:
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    true_positive = np.asarray(matches, dtype=np.float64)[order]
    false_positive = 1.0 - true_positive
    tp_cum = np.cumsum(true_positive)
    fp_cum = np.cumsum(false_positive)
    recalls = tp_cum / n_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index + 1])
    sampled: list[float] = []
    for recall in np.linspace(0.0, 1.0, 101):
        mask = recalls >= recall
        sampled.append(float(precisions[mask].max()) if np.any(mask) else 0.0)
    return float(np.mean(sampled))


def confusion_counts(
    ground_truth: Sequence[np.ndarray],
    predictions: Sequence[tuple[float, np.ndarray]],
    iou_threshold: float,
) -> tuple[int, int, int]:
    matches, _ = match_class(ground_truth, predictions, iou_threshold)
    true_positives = sum(1 for hit in matches if hit)
    false_positives = sum(1 for hit in matches if not hit)
    false_negatives = len(ground_truth) - true_positives
    return true_positives, false_positives, false_negatives


def compute_detection_metrics(
    gts_by_image: dict[str, list[tuple[int, np.ndarray]]],
    preds_by_image: dict[str, list[tuple[int, float, np.ndarray]]],
    class_names: Sequence[str],
    iou_thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
    operating_iou: float = 0.5,
) -> dict[str, Any]:
    """Compute mAP@0.5, mAP@0.5:0.95, and operating-point precision/recall."""
    per_class: dict[str, Any] = {}
    ap50_values: list[float] = []
    ap_all_values: list[float] = []
    total_tp = total_fp = total_fn = 0
    total_gt = total_pred = 0

    for class_id, name in enumerate(class_names):
        n_gt = 0
        n_pred = 0
        op_tp = op_fp = op_fn = 0
        matches_by_iou = {threshold: ([], []) for threshold in iou_thresholds}
        for image_id, gt_boxes in gts_by_image.items():
            class_gts = [box for cid, box in gt_boxes if cid == class_id]
            class_preds = [
                (score, box)
                for cid, score, box in preds_by_image.get(image_id, [])
                if cid == class_id
            ]
            n_gt += len(class_gts)
            n_pred += len(class_preds)
            true_positives, false_positives, false_negatives = confusion_counts(
                class_gts, class_preds, operating_iou
            )
            op_tp += true_positives
            op_fp += false_positives
            op_fn += false_negatives
            for threshold in iou_thresholds:
                matched, scores = match_class(class_gts, class_preds, threshold)
                matches_by_iou[threshold][0].extend(matched)
                matches_by_iou[threshold][1].extend(scores)

        ap_at = {
            threshold: average_precision(matched, scores, n_gt)
            for threshold, (matched, scores) in matches_by_iou.items()
        }
        ap50 = ap_at.get(operating_iou, 0.0)
        ap50_95 = float(np.mean(list(ap_at.values()))) if ap_at else 0.0
        precision = op_tp / (op_tp + op_fp) if (op_tp + op_fp) else 0.0
        recall = op_tp / n_gt if n_gt else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[name] = {
            "ap50": round(ap50, 6),
            "ap50_95": round(ap50_95, 6),
            "ground_truth": n_gt,
            "predictions": n_pred,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
        ap50_values.append(ap50)
        ap_all_values.append(ap50_95)
        total_tp += op_tp
        total_fp += op_fp
        total_fn += op_fn
        total_gt += n_gt
        total_pred += n_pred

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / total_gt if total_gt else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "map50": round(float(np.mean(ap50_values)) if ap50_values else 0.0, 6),
        "map50_95": round(float(np.mean(ap_all_values)) if ap_all_values else 0.0, 6),
        "iou_thresholds": [float(threshold) for threshold in iou_thresholds],
        "per_class": per_class,
        "operating_point": {
            "iou": operating_iou,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "ground_truth_boxes": total_gt,
            "predicted_boxes": total_pred,
        },
    }


def git_sha(repo_root: Path) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    sha = completed.stdout.strip()
    return sha or None


def package_version() -> Optional[str]:
    try:
        return importlib_metadata.version("edgeai-sentinel")
    except importlib_metadata.PackageNotFoundError:
        return None


def hardware_tags() -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "device_name": platform.node(),
        "cpu_model": platform.processor() or "unknown",
        "arch": platform.machine(),
        "os": platform.platform(),
        "cpu_cores_logical": os.cpu_count(),
        "ram_total_mb": round(psutil.virtual_memory().total / 1e6, 1),
        "is_raspberry_pi": False,
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text()
        if "Raspberry Pi" in text or "BCM" in text:
            info["is_raspberry_pi"] = True
            info["device_name"] = "Raspberry Pi"
        for line in text.splitlines():
            if "model name" in line.lower() or line.startswith("Model"):
                value = line.split(":", 1)[-1].strip()
                if value:
                    info["cpu_model"] = value
                    if not info["is_raspberry_pi"]:
                        info["device_name"] = value[:40]
                    break
    return info


def software_tags(repo_root: Path) -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "edgeai_sentinel": package_version(),
        "git_sha": git_sha(repo_root),
        "platform": platform.platform(),
    }


def is_synthetic_kind(dataset_kind: str) -> bool:
    lowered = dataset_kind.lower()
    return any(marker in lowered for marker in SYNTHETIC_MARKERS)


def evaluate_detector(
    model_path: Path,
    data_root: Path,
    split: str = "val",
    class_names: Optional[Sequence[str]] = None,
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.45,
    num_threads: int = 1,
    dataset_kind: str = DATASET_NOTE,
    claim: str = "not_for_production",
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run the ONNX engine over a labeled split and return a tagged metrics payload."""
    pairs = list_split_pairs(Path(data_root), split)
    names = resolve_class_names(explicit=class_names)
    engine = ONNXInferenceEngine(
        model_path=str(model_path),
        class_names=names,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        num_threads=num_threads,
        metrics_enabled=False,
    )
    input_size = engine.input_size
    gts_by_image: dict[str, list[tuple[int, np.ndarray]]] = {}
    preds_by_image: dict[str, list[tuple[int, float, np.ndarray]]] = {}
    try:
        for image_path, label_path in pairs:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Failed to read image: {image_path}")
            height, width = image.shape[:2]
            image_id = image_path.name
            gts_by_image[image_id] = parse_yolo_label(label_path, width, height)
            result = engine.infer(image)
            preds_by_image[image_id] = [
                (
                    det.class_id,
                    float(det.confidence),
                    np.array([det.x1, det.y1, det.x2, det.y2], dtype=np.float64),
                )
                for det in result.detections
            ]
    finally:
        engine.close()

    metrics = compute_detection_metrics(gts_by_image, preds_by_image, names)
    metrics["operating_point"]["confidence"] = conf_threshold
    resolved_claim = "not_for_production" if is_synthetic_kind(dataset_kind) else claim
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim": resolved_claim,
        "disclaimer": (
            "Do not publish these numbers as production accuracy unless dataset.kind "
            "is a documented real split and claim is measured."
        ),
        "hardware": hardware_tags(),
        "software": software_tags(repo_root),
        "model": {
            "path": str(Path(model_path)),
            "sha256": sha256_file(Path(model_path)),
            "class_names": list(names),
            "input_size": input_size,
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "threads": num_threads,
        },
        "dataset": {
            "root": str(Path(data_root)),
            "split": split,
            "kind": dataset_kind,
            "image_count": len(pairs),
            "label_count": len(pairs),
            "ground_truth_boxes": metrics["operating_point"]["ground_truth_boxes"],
        },
        "metrics": metrics,
    }


def write_results(payload: dict[str, Any], output_path: Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n")
    return target


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate an ONNX detector on a YOLO-format labeled split."
    )
    parser.add_argument("--model", type=str, required=True, help="Path to an ONNX model")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--split", type=str, default="val", choices=("train", "val"))
    parser.add_argument("--output", type=str, default="results/eval.json")
    parser.add_argument("--classes", nargs="+", default=None)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dataset-kind", type=str, default=DATASET_NOTE)
    parser.add_argument(
        "--claim",
        type=str,
        default="not_for_production",
        help="Overridden to not_for_production when --dataset-kind is synthetic/smoke",
    )
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    if not model_path.is_file():
        logger.error("Model not found: %s", model_path)
        return 1

    payload = evaluate_detector(
        model_path=model_path,
        data_root=Path(args.data_root),
        split=args.split,
        class_names=args.classes,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        num_threads=args.threads,
        dataset_kind=args.dataset_kind,
        claim=args.claim,
    )
    output = write_results(payload, Path(args.output))
    logger.info("Wrote %s (claim=%s)", output, payload["claim"])
    logger.info(
        "mAP@0.5=%.4f mAP@0.5:0.95=%.4f images=%s",
        payload["metrics"]["map50"],
        payload["metrics"]["map50_95"],
        payload["dataset"]["image_count"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
