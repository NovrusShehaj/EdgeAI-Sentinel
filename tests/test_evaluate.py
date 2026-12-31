"""Detection metric math and ONNX evaluation on the synthetic smoke set."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from edge.demo_model import write_demo_artifact
from scripts.test_data import DATASET_NOTE, generate_synthetic_dataset
from training.evaluate import (
    average_precision,
    box_iou,
    compute_detection_metrics,
    evaluate_detector,
    list_split_pairs,
    main,
    write_results,
    xywhn_to_xyxy,
)


def _box(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def test_xywhn_roundtrip_center_box():
    xyxy = xywhn_to_xyxy(0.5, 0.5, 0.15625, 0.125, 640, 640)
    assert xyxy == pytest.approx([270.0, 280.0, 370.0, 360.0])


def test_box_iou_identical_and_half_overlap():
    full = _box(0, 0, 10, 10)
    half = _box(0, 0, 10, 5)
    assert box_iou(full, full) == pytest.approx(1.0)
    assert box_iou(full, half) == pytest.approx(0.5)
    assert box_iou(full, _box(20, 20, 30, 30)) == pytest.approx(0.0)


def test_average_precision_perfect_and_empty():
    assert average_precision([True], [0.9], n_gt=1) == pytest.approx(1.0)
    assert average_precision([], [], n_gt=1) == pytest.approx(0.0)
    assert average_precision([], [], n_gt=0) == pytest.approx(1.0)
    assert average_precision([False], [0.8], n_gt=0) == pytest.approx(0.0)


def test_map50_perfect_match():
    gts = {"img.jpg": [(0, _box(0, 0, 10, 10))]}
    preds = {"img.jpg": [(0, 0.9, _box(0, 0, 10, 10))]}
    metrics = compute_detection_metrics(gts, preds, ["object"])
    assert metrics["map50"] == pytest.approx(1.0)
    assert metrics["operating_point"]["true_positives"] == 1
    assert metrics["operating_point"]["false_positives"] == 0


def test_map50_no_overlap_is_zero():
    gts = {"img.jpg": [(0, _box(0, 0, 10, 10))]}
    preds = {"img.jpg": [(0, 0.9, _box(50, 50, 60, 60))]}
    metrics = compute_detection_metrics(gts, preds, ["object"])
    assert metrics["map50"] == pytest.approx(0.0)
    assert metrics["operating_point"]["false_positives"] == 1
    assert metrics["operating_point"]["false_negatives"] == 1


def test_map50_at_iou_half_counts_as_match():
    gts = {"img.jpg": [(0, _box(0, 0, 10, 10))]}
    preds = {"img.jpg": [(0, 0.9, _box(0, 0, 10, 5))]}
    metrics = compute_detection_metrics(gts, preds, ["object"])
    assert metrics["map50"] == pytest.approx(1.0)
    assert metrics["map50_95"] < 1.0


def _write_matching_sample(root: Path) -> None:
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    cv2.rectangle(image, (270, 280), (370, 360), (255, 255, 255), -1)
    images = root / "val" / "images"
    labels = root / "val" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    cv2.imwrite(str(images / "0.jpg"), image)
    (labels / "0.txt").write_text("0 0.5 0.5 0.15625 0.125\n")


def test_evaluate_matching_geometry_is_map50_one(tmp_path):
    _write_matching_sample(tmp_path)
    model_path = tmp_path / "demo.onnx"
    write_demo_artifact(model_path)
    payload = evaluate_detector(
        model_path=model_path,
        data_root=tmp_path,
        split="val",
        conf_threshold=0.1,
        dataset_kind=DATASET_NOTE,
    )
    assert payload["schema"] == "edgeai-sentinel.eval.v1"
    assert payload["claim"] == "not_for_production"
    assert payload["metrics"]["map50"] == pytest.approx(1.0, abs=1e-6)
    assert payload["metrics"]["operating_point"]["true_positives"] == 1
    assert payload["hardware"]["arch"]
    assert payload["software"]["python"]
    assert payload["software"]["onnxruntime"]
    assert payload["model"]["sha256"]
    assert payload["dataset"]["image_count"] == 1


def test_evaluate_synthetic_split_writes_tagged_results(tmp_path):
    generate_synthetic_dataset(root=tmp_path, train_count=2, val_count=3)
    model_path = tmp_path / "demo.onnx"
    write_demo_artifact(model_path)
    output = tmp_path / "eval.json"
    payload = evaluate_detector(
        model_path=model_path,
        data_root=tmp_path,
        split="val",
        conf_threshold=0.1,
        dataset_kind=DATASET_NOTE,
        claim="measured",
    )
    write_results(payload, output)
    saved = json.loads(output.read_text())
    assert saved["claim"] == "not_for_production"
    assert saved["dataset"]["kind"] == DATASET_NOTE
    assert saved["dataset"]["image_count"] == 3
    assert saved["dataset"]["label_count"] == 3
    assert 0.0 <= saved["metrics"]["map50"] <= 1.0
    assert 0.0 <= saved["metrics"]["map50_95"] <= 1.0
    assert "cpu_model" in saved["hardware"]
    assert "ram_total_mb" in saved["hardware"]
    assert saved["software"]["numpy"]
    assert saved["software"]["opencv"]
    assert saved["model"]["class_names"] == ["object"]


def test_cli_writes_file_on_synthetic_split(tmp_path):
    generate_synthetic_dataset(root=tmp_path, train_count=1, val_count=2)
    model_path = tmp_path / "demo.onnx"
    write_demo_artifact(model_path)
    output = tmp_path / "results" / "eval_synthetic.json"
    code = main(
        [
            "--model",
            str(model_path),
            "--data-root",
            str(tmp_path),
            "--split",
            "val",
            "--output",
            str(output),
            "--conf",
            "0.1",
            "--threads",
            "1",
        ]
    )
    assert code == 0
    saved = json.loads(output.read_text())
    assert saved["schema"] == "edgeai-sentinel.eval.v1"
    assert saved["claim"] == "not_for_production"
    assert saved["dataset"]["image_count"] == 2


def test_missing_images_mentions_generator(tmp_path):
    with pytest.raises(FileNotFoundError, match="python scripts/test_data.py"):
        list_split_pairs(tmp_path, "val")


def test_missing_model_returns_error(tmp_path):
    generate_synthetic_dataset(root=tmp_path, train_count=1, val_count=1)
    code = main(
        [
            "--model",
            str(tmp_path / "missing.onnx"),
            "--data-root",
            str(tmp_path),
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    assert code == 1
