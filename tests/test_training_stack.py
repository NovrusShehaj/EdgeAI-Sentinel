"""CPU smoke tests for the train extra (torch / ultralytics / export)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scripts.test_data import generate_synthetic_dataset
from training.export import export_onnx

pytestmark = pytest.mark.training


def _tiny_data_yaml(tmp_path: Path, train_count: int = 4, val_count: int = 2) -> Path:
    root = tmp_path / "data"
    generate_synthetic_dataset(root=root, train_count=train_count, val_count=val_count)
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "nc": 1,
                "names": ["object"],
                "train": str(root / "train" / "images"),
                "val": str(root / "val" / "images"),
            }
        )
    )
    return data_yaml


def test_torch_numpy_roundtrip_with_pinned_numpy():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    assert np.__version__ == "1.26.4"
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    array = tensor.numpy()
    assert array.dtype == np.float32
    restored = torch.from_numpy(array.copy())
    assert torch.equal(tensor, restored)


def test_yolo_loads_pretrained_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "yolo-config"))
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    assert model.ckpt is not None or model.model is not None


def test_one_epoch_train_and_onnx_export(tmp_path, monkeypatch):
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "yolo-config"))
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics import YOLO

    data_yaml = _tiny_data_yaml(tmp_path)
    runs = tmp_path / "runs"
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml),
        epochs=1,
        imgsz=64,
        batch=2,
        device="cpu",
        project=str(runs),
        name="smoke",
        exist_ok=True,
        pretrained=True,
        verbose=False,
        workers=0,
        patience=1,
        plots=False,
        save=True,
    )
    checkpoint = runs / "smoke" / "weights" / "best.pt"
    assert checkpoint.is_file()

    output_dir = tmp_path / "export"
    output_dir.mkdir()
    exported = export_onnx(
        YOLO(str(checkpoint)),
        output_dir,
        imgsz=64,
        opset=17,
        simplify=True,
    )
    assert Path(exported).is_file()
    assert Path(exported).suffix == ".onnx"
    assert Path(exported).stat().st_size > 0
