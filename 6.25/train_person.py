from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "person_only_mixed.yaml"
RUNTIME_DATA_YAML = ROOT / "person_only_mixed_runtime.yaml"
BASE_MODEL = ROOT / "yolo11s.pt"
PROJECT_DIR = ROOT / "runs" / "detect" / "yolo11_person_exp"
CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = 0 if CUDA_AVAILABLE else "cpu"
IMGSZ = 1280 if CUDA_AVAILABLE else 640
BATCH = 2 if CUDA_AVAILABLE else 1


def starting_checkpoint():
    return Path(BASE_MODEL)


def runtime_data_yaml():
    dataset_dir = ROOT / "library_data_mixed"
    yaml_text = "\n".join([
        f"path: {dataset_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "nc: 1",
        "names:",
        "  0: person",
        "",
    ])
    RUNTIME_DATA_YAML.write_text(yaml_text, encoding="utf-8")
    return RUNTIME_DATA_YAML


def train_only_person():
    # Train a clean mixed-split experiment from YOLO11s.
    model_path = starting_checkpoint()
    data_yaml = runtime_data_yaml()
    print("Starting model:", model_path)
    print("Dataset config:", data_yaml)
    print("Device:", DEVICE, "imgsz:", IMGSZ, "batch:", BATCH)
    model = YOLO(str(model_path))

    train_result = model.train(
        data=str(data_yaml),
        epochs=80,
        imgsz=IMGSZ,       # Higher resolution helps distant small-person boxes.
        batch=BATCH,
        device=DEVICE,
        workers=0,         # Safer on Windows.
        patience=25,
        optimizer="AdamW",
        lr0=0.00018,
        lrf=0.08,
        cos_lr=True,
        warmup_epochs=3,
        single_cls=True,
        close_mosaic=25,
        mosaic=0.45,
        scale=0.5,
        mixup=0.0,
        translate=0.08,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.01,
        hsv_s=0.45,
        hsv_v=0.3,
        erasing=0.15,
        box=8.5,
        cls=0.35,
        val=True,
        plots=True,
        save=True,
        save_period=10,
        project=str(PROJECT_DIR),
        name="train_small_person_mixed",
        exist_ok=False,
    )

    best_model = Path(train_result.save_dir) / "weights" / "best.pt"
    print("Training complete. Best model path:", best_model)


if __name__ == "__main__":
    train_only_person()




