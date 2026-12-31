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

logger = logging.getLogger(__name__)

SCHEMA = "edgeai-sentinel.eval.v1"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png"}
COCO_IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * index, 2) for index in range(10))
SYNTHETIC_MARKERS = ("synthetic", "smoke")
DEFAULT_DATASET_KIND = "synthetic-white-rectangle-smoke"
CLAIM_NOT_FOR_PRODUCTION = "not_for_production"
CLAIM_MEASURED = "measured"
ALLOWED_CLAIMS = (CLAIM_NOT_FOR_PRODUCTION, CLAIM_MEASURED)
DEFAULT_MAP_CONF = 0.001
DEFAULT_OPERATING_CONF = 0.45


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
    path: Path,
    image_width: int,
    image_height: int,
    class_names: Sequence[str],
) -> list[tuple[int, np.ndarray]]:
    """Parse a YOLO txt label into (class_id, xyxy) boxes."""
    text = path.read_text().strip()
    if not text:
        return []
    boxes: list[tuple[int, np.ndarray]] = []
    n_classes = len(class_names)
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Expected YOLO 'class cx cy w h' in {path}, got: {line!r}")
        try:
            class_id = int(parts[0], 10)
        except ValueError as exc:
            raise ValueError(f"Class id must be an integer in {path}, got: {parts[0]!r}") from exc
        if class_id < 0 or class_id >= n_classes:
            raise ValueError(
                f"Class id {class_id} in {path} is outside 0..{n_classes - 1} "
                f"for class_names={list(class_names)!r}"
            )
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


def average_precision(
    matches: Sequence[bool], scores: Sequence[float], n_gt: int
) -> Optional[float]:
    """COCO-style 101-point interpolated average precision.

    Returns None when the class has no ground truth so callers can exclude it
    from the mean (COCO). Extra predictions on a zero-GT class are still
    counted at the operating point.
    """
    if n_gt <= 0:
        return None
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


def _round_or_none(value: Optional[float], digits: int = 6) -> Optional[float]:
    return None if value is None else round(value, digits)


def compute_detection_metrics(
    gts_by_image: dict[str, list[tuple[int, np.ndarray]]],
    preds_by_image: dict[str, list[tuple[int, float, np.ndarray]]],
    class_names: Sequence[str],
    iou_thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
    operating_iou: float = 0.5,
    operating_conf: float = DEFAULT_OPERATING_CONF,
) -> dict[str, Any]:
    """Compute mAP@0.5, mAP@0.5:0.95, and operating-point precision/recall.

    Average precision uses every prediction (typically from a low map-conf
    decode). Operating-point P/R/F1 keeps only scores >= operating_conf.
    Classes with zero ground-truth boxes are omitted from the mAP mean.
    """
    per_class: dict[str, Any] = {}
    ap50_values: list[float] = []
    ap_all_values: list[float] = []
    total_tp = total_fp = total_fn = 0
    total_gt = 0
    total_pred_op = 0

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
            op_preds = [(score, box) for score, box in class_preds if score >= operating_conf]
            matched_op, _ = match_class(class_gts, op_preds, operating_iou)
            true_positives = sum(1 for hit in matched_op if hit)
            op_tp += true_positives
            op_fp += len(matched_op) - true_positives
            op_fn += len(class_gts) - true_positives
            for threshold in iou_thresholds:
                matched, scores = match_class(class_gts, class_preds, threshold)
                matches_by_iou[threshold][0].extend(matched)
                matches_by_iou[threshold][1].extend(scores)

        ap_at = {
            threshold: average_precision(matched, scores, n_gt)
            for threshold, (matched, scores) in matches_by_iou.items()
        }
        ap50 = ap_at.get(operating_iou)
        defined = [value for value in ap_at.values() if value is not None]
        ap50_95 = float(np.mean(defined)) if defined else None
        precision = op_tp / (op_tp + op_fp) if (op_tp + op_fp) else 0.0
        recall = op_tp / n_gt if n_gt else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[name] = {
            "ap50": _round_or_none(ap50),
            "ap50_95": _round_or_none(ap50_95),
            "ground_truth": n_gt,
            "predictions": n_pred,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
        if ap50 is not None:
            ap50_values.append(ap50)
        if ap50_95 is not None:
            ap_all_values.append(ap50_95)
        total_tp += op_tp
        total_fp += op_fp
        total_fn += op_fn
        total_gt += n_gt
        total_pred_op += op_tp + op_fp

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / total_gt if total_gt else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "map50": _round_or_none(float(np.mean(ap50_values)) if ap50_values else None),
        "map50_95": _round_or_none(float(np.mean(ap_all_values)) if ap_all_values else None),
        "iou_thresholds": [float(threshold) for threshold in iou_thresholds],
        "per_class": per_class,
        "operating_point": {
            "iou": operating_iou,
            "confidence": operating_conf,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "ground_truth_boxes": total_gt,
            "predicted_boxes": total_pred_op,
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


def _is_raspberry_pi() -> bool:
    model_path = Path("/proc/device-tree/model")
    if model_path.is_file():
        try:
            model = model_path.read_text(errors="ignore")
        except OSError:
            model = ""
        if "Raspberry Pi" in model:
            return True
    cpuinfo = Path("/proc/cpuinfo")
    return cpuinfo.is_file() and "Raspberry Pi" in cpuinfo.read_text()


def hardware_tags(*, include_hostname: bool = False) -> dict[str, Any]:
    info: dict[str, Any] = {
        "cpu_model": platform.processor() or "unknown",
        "arch": platform.machine(),
        "os": platform.platform(),
        "cpu_cores_logical": os.cpu_count(),
        "ram_total_mb": round(psutil.virtual_memory().total / 1e6, 1),
        "is_raspberry_pi": _is_raspberry_pi(),
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if "model name" in line.lower() or line.startswith("Model"):
                value = line.split(":", 1)[-1].strip()
                if value:
                    info["cpu_model"] = value
                    break
    info["device_name"] = "Raspberry Pi" if info["is_raspberry_pi"] else str(info["cpu_model"])[:40]
    if include_hostname:
        info["hostname"] = socket.gethostname()
    return info


def software_tags(repo_root: Path) -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "edgeai_sentinel": package_version(),
        "git_sha": git_sha(repo_root),
    }


def is_synthetic_kind(dataset_kind: str) -> bool:
    lowered = dataset_kind.lower()
    return any(marker in lowered for marker in SYNTHETIC_MARKERS)


def resolve_claim(dataset_kind: str, claim: str) -> str:
    if claim not in ALLOWED_CLAIMS:
        raise ValueError(f"claim must be one of {ALLOWED_CLAIMS}, got {claim!r}")
    if claim == CLAIM_MEASURED and is_synthetic_kind(dataset_kind):
        raise ValueError(
            "claim=measured requires a non-synthetic --dataset-kind "
            "(synthetic/smoke splits are not_for_production only)"
        )
    return claim


def public_path(path: Path, repo_root: Path) -> str:
    """Prefer a repo-relative path; fall back to the basename for paths outside Git."""
    try:
        return str(Path(path).resolve().relative_to(Path(repo_root).resolve()))
    except ValueError:
        return Path(path).name


def evaluate_detector(
    model_path: Path,
    data_root: Path,
    split: str = "val",
    class_names: Optional[Sequence[str]] = None,
    conf_threshold: float = DEFAULT_OPERATING_CONF,
    map_conf: float = DEFAULT_MAP_CONF,
    nms_iou_threshold: float = 0.45,
    num_threads: int = 1,
    dataset_kind: str = DEFAULT_DATASET_KIND,
    claim: str = CLAIM_NOT_FOR_PRODUCTION,
    repo_root: Path = REPO_ROOT,
    include_hostname: bool = False,
) -> dict[str, Any]:
    """Run the ONNX engine over a labeled split and return a tagged metrics payload."""
    resolved_claim = resolve_claim(dataset_kind, claim)
    pairs = list_split_pairs(Path(data_root), split)
    names = resolve_class_names(explicit=class_names)
    engine = ONNXInferenceEngine(
        model_path=str(model_path),
        class_names=names,
        conf_threshold=map_conf,
        iou_threshold=nms_iou_threshold,
        num_threads=num_threads,
        metrics_enabled=False,
    )
    input_size = engine.input_size
    gts_by_image: dict[str, list[tuple[int, np.ndarray]]] = {}
    preds_by_image: dict[str, list[tuple[int, float, np.ndarray]]] = {}
    nonempty_labels = 0
    try:
        for image_path, label_path in pairs:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Failed to read image: {image_path}")
            height, width = image.shape[:2]
            image_id = image_path.name
            boxes = parse_yolo_label(label_path, width, height, names)
            gts_by_image[image_id] = boxes
            if boxes:
                nonempty_labels += 1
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

    metrics = compute_detection_metrics(
        gts_by_image,
        preds_by_image,
        names,
        operating_conf=conf_threshold,
    )
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim": resolved_claim,
        "disclaimer": (
            "Do not publish these numbers as production accuracy unless dataset.kind "
            "is a documented real split and claim is measured."
        ),
        "hardware": hardware_tags(include_hostname=include_hostname),
        "software": software_tags(repo_root),
        "model": {
            "path": public_path(Path(model_path), repo_root),
            "sha256": sha256_file(Path(model_path)),
            "class_names": list(names),
            "input_size": input_size,
            "map_conf": map_conf,
            "operating_conf": conf_threshold,
            "nms_iou_threshold": nms_iou_threshold,
            "threads": num_threads,
        },
        "dataset": {
            "root": public_path(Path(data_root), repo_root),
            "split": split,
            "kind": dataset_kind,
            "image_count": len(pairs),
            "nonempty_label_files": nonempty_labels,
            "ground_truth_boxes": metrics["operating_point"]["ground_truth_boxes"],
        },
        "metrics": metrics,
    }


def write_results(payload: dict[str, Any], output_path: Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n")
    return target


def _format_map(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="Evaluate an ONNX detector on a YOLO-format labeled split."
    )
    parser.add_argument("--model", type=str, required=True, help="Path to an ONNX model")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--split", type=str, default="val", choices=("train", "val", "test"))
    parser.add_argument("--output", type=str, default="results/eval.json")
    parser.add_argument("--classes", nargs="+", default=None)
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_OPERATING_CONF,
        help="Operating-point confidence for precision/recall/F1",
    )
    parser.add_argument(
        "--map-conf",
        type=float,
        default=DEFAULT_MAP_CONF,
        dest="map_conf",
        help="Low decode threshold used for the mAP PR curve (default 0.001)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold passed to the ONNX engine",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dataset-kind", type=str, default=DEFAULT_DATASET_KIND)
    parser.add_argument(
        "--claim",
        type=str,
        choices=ALLOWED_CLAIMS,
        default=CLAIM_NOT_FOR_PRODUCTION,
        help="measured is rejected when --dataset-kind looks like synthetic/smoke",
    )
    parser.add_argument(
        "--include-hostname",
        action="store_true",
        help="Include hostname in hardware tags (off by default for publishable files)",
    )
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    if not model_path.is_file():
        logger.error("Model not found: %s", model_path)
        return 1

    try:
        payload = evaluate_detector(
            model_path=model_path,
            data_root=Path(args.data_root),
            split=args.split,
            class_names=args.classes,
            conf_threshold=args.conf,
            map_conf=args.map_conf,
            nms_iou_threshold=args.iou,
            num_threads=args.threads,
            dataset_kind=args.dataset_kind,
            claim=args.claim,
            include_hostname=args.include_hostname,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    output = write_results(payload, Path(args.output))
    logger.info("Wrote %s (claim=%s)", output, payload["claim"])
    logger.info(
        "mAP@0.5=%s mAP@0.5:0.95=%s images=%s",
        _format_map(payload["metrics"]["map50"]),
        _format_map(payload["metrics"]["map50_95"]),
        payload["dataset"]["image_count"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
