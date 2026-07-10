# Fine-Tuning YOLO11 with DeepSORT for Library Seat Occupancy Monitoring

This project contains two main parts:

1. `6.25/`: training code and experiment outputs for a person-only YOLO detector.
2. `YOLOv11-DeepSort/YOLOv11-DeepSort/`: the detection, DeepSort tracking, ROI counting, and Tkinter UI application.

The training module produces a fine-tuned YOLO model. The application module uses YOLO + DeepSort to detect people, assign tracking IDs, count enter/leave events inside selected seat regions, and display the result through a desktop UI.

## Project Structure

```text
Fine-Tuning YOLO11 with DeepSORT for Library Seat Occupancy Monitoring/
                              # key files and directories
  6.25/
    train_person.py
    person_only_mixed.yaml
    yolo11s.pt
    library_data_mixed/       # local training dataset; optional for GitHub if too large
    runs/detect/yolo11_person_exp/
      train_small_person_mixed-2/
        weights/best.pt
        results.csv
        results.png

  YOLOv11-DeepSort/
    YOLOv11-DeepSort/
      main_ui.py
      roi_enter_exit.py
      main_yolov11.py
      main_yolov8.py
      deep_sort/
      video/
      outputs/                # generated results; optional for GitHub
      yolo11l.pt
      yolov8l.pt
```

This tree lists the important project files. It does not mean every local cache, output, intermediate checkpoint, or dataset file must be uploaded to GitHub.

## Part 1: Training Module (`6.25`)

The `6.25` folder is used to train a custom person-only YOLO detector.

Important files:

- `train_person.py`: training script.
- `person_only_mixed.yaml`: dataset configuration.
- `yolo11s.pt`: base YOLO model used for fine-tuning.
- `library_data_mixed/`: mixed person dataset in YOLO format.
- `runs/detect/yolo11_person_exp/.../weights/best.pt`: best fine-tuned model.
- `runs/detect/yolo11_person_exp/.../results.csv`: training and validation metrics.

Training command:

```bash
cd 6.25
python train_person.py
```

The final fine-tuned model used by the detection system is:

```text
6.25/runs/detect/yolo11_person_exp/train_small_person_mixed-2/weights/best.pt
```

Training configuration:

- Base model: `yolo11s.pt`
- Task: person-only detection
- Image size: `1280` with CUDA, `640` on CPU
- Epochs: `80`
- Batch size: `2` with CUDA, `1` on CPU
- Optimizer: `AdamW`
- Dataset config: `person_only_mixed.yaml`

Final validation metrics from epoch 80:

| Metric | Value |
| --- | ---: |
| Precision(B) | 0.92914 |
| Recall(B) | 0.80770 |
| mAP50(B) | 0.89190 |
| mAP50-95(B) | 0.72879 |

## Part 2: Detection, Tracking, and UI Module (`YOLOv11-DeepSort`)

The `YOLOv11-DeepSort/YOLOv11-DeepSort` folder is used for inference and visualization.

Main files:

- `main_ui.py`: Tkinter desktop UI for uploading a video, selecting multiple seat ROIs, and monitoring seat occupancy.
- `roi_enter_exit.py`: ROI-based enter/leave counting pipeline.
- `main_yolov11.py`: YOLOv11 + DeepSort video detection pipeline.
- `main_yolov8.py`: YOLOv8 baseline pipeline.
- `deep_sort/`: DeepSort tracker and ReID checkpoint.
- `video/`: sample input videos.
- `outputs/`: generated result videos.

The system supports several model modes:

| Mode | Description |
| --- | --- |
| `yolo11` | YOLOv11 baseline model, default mode |
| `yolov8` | YOLOv8 baseline model |
| `finetuned` | custom model trained in `6.25` |
| `baseline` | alias for YOLOv11 baseline |

When `SEAT_MODEL_MODE=finetuned`, the code loads:

```text
6.25/runs/detect/yolo11_person_exp/train_small_person_mixed-2/weights/best.pt
```

This works because `6.25` and `YOLOv11-DeepSort` are sibling folders under the project root.

## Installation

Python 3.10 or newer is recommended.

```bash
cd "Fine-Tuning YOLO11 with DeepSORT for Library Seat Occupancy Monitoring"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For GPU acceleration, install the CUDA-compatible `torch` and `torchvision` packages for your CUDA version.

## Run the UI

```bash
cd YOLOv11-DeepSort/YOLOv11-DeepSort
python main_ui.py
```

UI workflow:

1. Click `Import Local Video`.
2. Select a local video file.
3. Click `Select Seat ROI`.
4. Draw one seat region at a time in the OpenCV ROI window.
5. Press `ESC` after all seat ROIs are selected.
6. Click `Start Play`.
7. The UI displays each seat's `In`, `Out`, and `Occupied/Empty` status.

Run the UI with the fine-tuned model:

```powershell
cd YOLOv11-DeepSort/YOLOv11-DeepSort
$env:SEAT_MODEL_MODE="finetuned"
python main_ui.py
```

## Run ROI Enter/Leave Counting

Default YOLOv11 baseline:

```bash
cd YOLOv11-DeepSort/YOLOv11-DeepSort
python roi_enter_exit.py
```

Fine-tuned model:

```powershell
cd YOLOv11-DeepSort/YOLOv11-DeepSort
$env:SEAT_MODEL_MODE="finetuned"
python roi_enter_exit.py
```

The script opens the sample video in `video/`, asks the user to select an ROI, and writes the processed result to:

```text
outputs/roi_<model_mode>/output.avi
```

## Test Cases and Results

| Test case | Command / Input | Expected result | Observed result |
| --- | --- | --- | --- |
| Syntax validation | Compile `main_ui.py`, `main_yolov11.py`, and `roi_enter_exit.py` | All scripts compile successfully | Passed |
| Fine-tuned detector training | `python train_person.py` | YOLO person-only detector is trained and `best.pt` is saved | Passed |
| Fine-tuned validation | training result at epoch 80 | mAP50 and mAP50-95 are reported | mAP50 `0.89190`, mAP50-95 `0.72879` |
| ROI pipeline with fine-tuned YOLO | `SEAT_MODEL_MODE=finetuned python roi_enter_exit.py` | Output video with ROI, person boxes, track IDs, and Enter/Leave counts | Passed: `outputs/roi_finetuned/output.avi` |
| ROI pipeline with YOLOv11 baseline | `SEAT_MODEL_MODE=yolo11 python roi_enter_exit.py` | Output video with YOLOv11 detections and DeepSort tracking | Passed: `outputs/roi_yolo11/output.avi` |
| ROI pipeline with YOLOv8 baseline | `SEAT_MODEL_MODE=yolov8 python roi_enter_exit.py` | Output video for baseline comparison | Passed: `outputs/roi_yolov8/output.avi` |
| Multi-seat UI workflow | `python main_ui.py` | User can import video, select multiple seat ROIs, and view seat-level statistics | Passed manually |

## Implementation Summary

The YOLO detector first detects people in each video frame. Each person bounding box is converted to the format required by DeepSort. DeepSort assigns a stable tracking ID to each person. For ROI counting, the system checks whether the center point of each tracked person is inside the selected ROI. A transition from outside to inside increases the `In` count, while a transition from inside to outside increases the `Out` count.

The UI reuses the ROI and tracking logic from `roi_enter_exit.py`, so the script pipeline and the UI use the same model settings, confidence threshold, class filter, and DeepSort configuration.

## Submission Notes

For GitHub submission, do not upload unnecessary generated files if the repository becomes too large.

Recommended to include:

- Source code
- `README.md`
- `requirements.txt`
- Training script and dataset config
- Final model `best.pt`, or a download link if the file is too large
- Key result files such as `results.csv` and `results.png`

Usually not necessary to include:

- All intermediate epoch weights
- Python cache files
- Large generated output videos
- Dataset cache files

If GitHub rejects large files, use Git LFS, GitHub Releases, or an external download link for model weights and videos.
