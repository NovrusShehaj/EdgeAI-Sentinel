"""Detection metric math and ONNX evaluation on the synthetic smoke set."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from edge.config import REPO_ROOT
from edge.demo_model import write_demo_artifact
from scripts.test_data import DATASET_NOTE, generate_synthetic_dataset
from training.evaluate import (
    DEFAULT_DATASET_KIND,
    average_precision,
    box_iou,
    compute_detection_metrics,
    evaluate_detector,
    hardware_tags,
    list_split_pairs,
    main,
    parse_yolo_label,
    public_path,
    resolve_claim,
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
    assert average_precision([], [], n_gt=0) is None
    assert average_precision([False], [0.8], n_gt=0) is None


def test_average_precision_partial_recall():
    # Two GT; one TP then one FP. Recall saturates at 0.5 so 51 of 101 samples hit.
    ap = average_precision([True, False], [0.9, 0.8], n_gt=2)
    assert ap == pytest.approx(51 / 101)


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


def test_map_uses_low_scores_operating_point_does_not():
    gts = {"img.jpg": [(0, _box(0, 0, 10, 10))]}
    preds = {"img.jpg": [(0, 0.2, _box(0, 0, 10, 10))]}
    metrics = compute_detection_metrics(gts, preds, ["object"], operating_conf=0.45)
    assert metrics["map50"] == pytest.approx(1.0)
    assert metrics["operating_point"]["true_positives"] == 0
    assert metrics["operating_point"]["false_negatives"] == 1
    assert metrics["operating_point"]["predicted_boxes"] == 0


def test_zero_gt_class_excluded_from_map_mean():
    gts = {"img.jpg": [(0, _box(0, 0, 10, 10))]}
    preds = {"img.jpg": [(0, 0.9, _box(0, 0, 10, 10))]}
    metrics = compute_detection_metrics(gts, preds, ["object", "other"])
    assert metrics["per_class"]["other"]["ap50"] is None
    assert metrics["per_class"]["other"]["ground_truth"] == 0
    assert metrics["map50"] == pytest.approx(1.0)


def test_empty_labels_skip_map_and_count_false_positives():
    gts = {"img.jpg": []}
    preds = {"img.jpg": [(0, 0.9, _box(0, 0, 10, 10))]}
    metrics = compute_detection_metrics(gts, preds, ["object"])
    assert metrics["map50"] is None
    assert metrics["per_class"]["object"]["ap50"] is None
    assert metrics["operating_point"]["false_positives"] == 1
    assert metrics["operating_point"]["true_positives"] == 0


def test_duplicate_predictions_one_true_positive():
    gts = {"img.jpg": [(0, _box(0, 0, 10, 10))]}
    preds = {
        "img.jpg": [
            (0, 0.9, _box(0, 0, 10, 10)),
            (0, 0.8, _box(0, 0, 10, 10)),
        ]
    }
    metrics = compute_detection_metrics(gts, preds, ["object"])
    assert metrics["operating_point"]["true_positives"] == 1
    assert metrics["operating_point"]["false_positives"] == 1
    assert metrics["operating_point"]["false_negatives"] == 0


def test_parse_yolo_label_rejects_non_integer_and_oob_class(tmp_path):
    names = ["object"]
    fractional = tmp_path / "fractional.txt"
    fractional.write_text("0.7 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ValueError, match="integer"):
        parse_yolo_label(fractional, 640, 640, names)

    oob = tmp_path / "oob.txt"
    oob.write_text("3 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ValueError, match="outside"):
        parse_yolo_label(oob, 640, 640, names)


def test_parse_yolo_label_skips_blank_lines(tmp_path):
    path = tmp_path / "ok.txt"
    path.write_text("\n0 0.5 0.5 0.15625 0.125\n\n")
    boxes = parse_yolo_label(path, 640, 640, ["object"])
    assert len(boxes) == 1
    assert boxes[0][0] == 0


def test_default_dataset_kind_matches_generator():
    assert DEFAULT_DATASET_KIND == DATASET_NOTE


def test_measured_claim_rejected_for_synthetic():
    with pytest.raises(ValueError, match="not_for_production"):
        resolve_claim(DATASET_NOTE, "measured")
    assert resolve_claim("held-out-real", "measured") == "measured"


def test_hardware_hostname_is_opt_in():
    assert "hostname" not in hardware_tags()
    assert hardware_tags(include_hostname=True)["hostname"]


def test_public_path_uses_basename_outside_repo(tmp_path):
    nested = tmp_path / "models" / "demo.onnx"
    nested.parent.mkdir()
    nested.write_text("x")
    assert public_path(nested, REPO_ROOT) == "demo.onnx"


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
    assert "hostname" not in payload["hardware"]
    assert payload["software"]["python"]
    assert payload["software"]["onnxruntime"]
    assert "platform" not in payload["software"]
    assert payload["model"]["sha256"]
    assert payload["model"]["path"] == "demo.onnx"
    assert payload["model"]["map_conf"] == pytest.approx(0.001)
    assert payload["model"]["operating_conf"] == pytest.approx(0.1)
    assert payload["model"]["nms_iou_threshold"] == pytest.approx(0.45)
    assert payload["dataset"]["image_count"] == 1
    assert payload["dataset"]["nonempty_label_files"] == 1
    assert payload["dataset"]["root"] == tmp_path.name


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
    )
    write_results(payload, output)
    saved = json.loads(output.read_text())
    assert saved["claim"] == "not_for_production"
    assert saved["dataset"]["kind"] == DATASET_NOTE
    assert saved["dataset"]["image_count"] == 3
    assert saved["dataset"]["nonempty_label_files"] == 3
    assert 0.0 <= saved["metrics"]["map50"] <= 1.0
    assert 0.0 <= saved["metrics"]["map50_95"] <= 1.0
    assert "cpu_model" in saved["hardware"]
    assert "ram_total_mb" in saved["hardware"]
    assert "hostname" not in saved["hardware"]
    assert saved["software"]["numpy"]
    assert saved["software"]["opencv"]
    assert saved["model"]["class_names"] == ["object"]


def test_evaluate_rejects_measured_claim_on_synthetic(tmp_path):
    generate_synthetic_dataset(root=tmp_path, train_count=1, val_count=1)
    model_path = tmp_path / "demo.onnx"
    write_demo_artifact(model_path)
    with pytest.raises(ValueError, match="measured"):
        evaluate_detector(
            model_path=model_path,
            data_root=tmp_path,
            split="val",
            dataset_kind=DATASET_NOTE,
            claim="measured",
        )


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
    assert "hostname" not in saved["hardware"]


def test_cli_include_hostname_and_measured_rejected(tmp_path):
    generate_synthetic_dataset(root=tmp_path, train_count=1, val_count=1)
    model_path = tmp_path / "demo.onnx"
    write_demo_artifact(model_path)
    output = tmp_path / "out.json"
    ok = main(
        [
            "--model",
            str(model_path),
            "--data-root",
            str(tmp_path),
            "--output",
            str(output),
            "--include-hostname",
        ]
    )
    assert ok == 0
    saved = json.loads(output.read_text())
    assert saved["hardware"]["hostname"]

    rejected = main(
        [
            "--model",
            str(model_path),
            "--data-root",
            str(tmp_path),
            "--output",
            str(tmp_path / "measured.json"),
            "--claim",
            "measured",
        ]
    )
    assert rejected == 1
    assert not (tmp_path / "measured.json").exists()


def test_cli_rejects_unknown_claim():
    with pytest.raises(SystemExit):
        main(["--model", "x.onnx", "--claim", "production-ready"])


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


def test_evaluate_fails_loudly_on_oob_class_id(tmp_path):
    _write_matching_sample(tmp_path)
    (tmp_path / "val" / "labels" / "0.txt").write_text("3 0.5 0.5 0.15625 0.125\n")
    model_path = tmp_path / "demo.onnx"
    write_demo_artifact(model_path)
    with pytest.raises(ValueError, match="Class id 3"):
        evaluate_detector(
            model_path=model_path,
            data_root=tmp_path,
            split="val",
            dataset_kind=DATASET_NOTE,
        )
