import numpy as np
import cv2
from ultralytics import YOLO
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import torchvision.transforms as transforms
from PIL import Image
import time
from pathlib import Path
from tqdm import tqdm
from deep_sort.utils.parser import get_config
from deep_sort.deep_sort import DeepSort

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parents[1]
os.chdir(SCRIPT_DIR)

FINETUNED_MODEL_PATH = WORKSPACE_ROOT / "6.25" / "runs" / "detect" / "yolo11_person_exp" / "train_small_person_mixed-2" / "weights" / "best.pt"
BASELINE_YOLO11_MODEL_PATH = WORKSPACE_ROOT / "6.25" / "yolo11s.pt"
BASELINE_YOLOV11L_MODEL_PATH = SCRIPT_DIR / "yolo11l.pt"
MODEL_MODE = os.environ.get("SEAT_MODEL_MODE", "finetuned").lower()  # options: finetuned, baseline, yolo11s, yolov11l
MODEL_PATHS = {
    "finetuned": FINETUNED_MODEL_PATH,
    "baseline": BASELINE_YOLO11_MODEL_PATH,
    "yolo11": BASELINE_YOLO11_MODEL_PATH,
    "yolo11s": BASELINE_YOLO11_MODEL_PATH,
    "yolo11l": BASELINE_YOLOV11L_MODEL_PATH,
}
if MODEL_MODE not in MODEL_PATHS:
    raise ValueError(f"Unknown SEAT_MODEL_MODE={MODEL_MODE!r}. Use finetuned, baseline, yolo11s, or yolov11l.")
PERSON_MODEL_PATH = MODEL_PATHS[MODEL_MODE]
DETECTION_CONF = 0.15
PERSON_CLASS_IDS = [0]
PERSON_LABEL = "person"

palette = (2 ** 11 - 1, 2 ** 15 - 1, 2 ** 20 - 1)
cfg = get_config()
cfg.merge_from_file("deep_sort/configs/deep_sort.yaml")
deepsort = DeepSort(cfg.DEEPSORT.REID_CKPT,
                    max_dist=cfg.DEEPSORT.MAX_DIST, min_confidence=DETECTION_CONF,
                    nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP, max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
                    max_age=cfg.DEEPSORT.MAX_AGE, n_init=cfg.DEEPSORT.N_INIT, nn_budget=cfg.DEEPSORT.NN_BUDGET,
                    use_cuda=True)

def select_roi(frame, window_name="Select ROI"):
    """
    让用户在帧上框选一个矩形区域作为ROI（感兴趣区域）。
    返回 (x, y, w, h)，若用户取消则返回 None。
    """
    roi = cv2.selectROI(window_name, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_name)
    if roi == (0, 0, 0, 0):
        return None
    return roi

def update_tracker(bboxes, image):
    bbox_xywh = []
    confs = []
    clss = []

    for x1, y1, x2, y2, cls_id, conf in bboxes:
        obj = [
            int((x1+x2)/2), int((y1+y2)/2),
            x2-x1, y2-y1
        ]
        bbox_xywh.append(obj)
        confs.append(conf)
        clss.append(cls_id)

    xywhs = torch.Tensor(bbox_xywh)
    confss = torch.Tensor(confs)

    outputs = deepsort.update(xywhs, confss, clss, image)

    bboxes2draw = []
    face_bboxes = []
    current_ids = []
    for value in list(outputs):
        x1, y1, x2, y2, cls_, track_id = value
        bboxes2draw.append(
            (x1, y1, x2, y2, cls_, track_id)
        )
        current_ids.append(track_id)

    return bboxes2draw

def get_bounding_box_center_frame(frame, model, names, object_class, roi=None, id_state_dict=None, total_enter=None, total_leave=None):
    """
    检测并跟踪目标，同时判断是否进入/离开ROI区域。
    - roi: (x, y, w, h) 用户选择的区域
    - id_state_dict: 字典，记录每个track_id上一次是否在ROI内
    - total_enter, total_leave: 可变对象（如列表），用于累计进入/离开总次数
    """
    bbox_coordinates = []
    frame_copy = frame.copy()

    results = model(frame, conf=DETECTION_CONF, classes=PERSON_CLASS_IDS, verbose=False)
    bboxes = []

    for result in results:
        for r in result.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = r
            x1 = int(x1); x2 = int(x2); y1 = int(y1); y2 = int(y2)
            class_id = int(class_id)
            if class_id in PERSON_CLASS_IDS and score > DETECTION_CONF:
                bboxes.append((x1, y1, x2, y2, class_id, score))

    bboxes_tracker = update_tracker(bboxes, frame_copy)

    # 若ROI有效，绘制半透明矩形
    if roi is not None:
        xr, yr, wr, hr = roi
        overlay = frame_copy.copy()
        cv2.rectangle(overlay, (xr, yr), (xr+wr, yr+hr), (0, 255, 0), -1)
        frame_copy = cv2.addWeighted(overlay, 0.3, frame_copy, 0.7, 0)
        cv2.rectangle(frame_copy, (xr, yr), (xr+wr, yr+hr), (0, 255, 0), 2)

    for r in bboxes_tracker:
        x1, y1, x2, y2, class_id, track_id = map(int, r[:6])
        class_name = PERSON_LABEL

        # 计算目标中心点（使用边界框底部中心点，也可用几何中心）
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2   # 几何中心，若需底部中心可使用 y2

        event_text = ""
        is_inside = False
        if roi is not None:
            xr, yr, wr, hr = roi
            # 判断中心点是否在ROI内
            is_inside = (xr <= center_x <= xr+wr) and (yr <= center_y <= yr+hr)

            # 更新状态字典
            prev_inside = id_state_dict.get(track_id, False)
            if is_inside and not prev_inside:
                event_text = " Enter"
                total_enter[0] += 1
            elif not is_inside and prev_inside:
                event_text = " Exit"
                total_leave[0] += 1
            # 更新状态
            id_state_dict[track_id] = is_inside

        bbox_coordinates.append([x1, y1, x2, y2, class_name, track_id])

        # 绘制ID和类别，以及事件文字
        display_str = f"ID: {track_id}, {class_name}{event_text}"
        text_size, _ = cv2.getTextSize(display_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        text_x = center_x - text_size[0] // 2
        text_y = y1 - 10
        cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame_copy, display_str, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    # 在右上角显示累计进入/离开人数
    if roi is not None:
        info_y = 30
        cv2.putText(frame_copy, f"Enter: {total_enter[0]}", (frame.shape[1]-150, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(frame_copy, f"Leave: {total_leave[0]}", (frame.shape[1]-150, info_y+30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    return bbox_coordinates, bboxes_tracker, frame_copy

def load_image_pairs(data_path, drive, camera_2='image_02', camera_3='image_03'):
    left_image_folder = os.path.join(data_path, drive, camera_2, 'data')
    left_image_files = sorted(os.listdir(left_image_folder))
    return left_image_folder, left_image_files

def display_image_pair(index, left_image_folder, left_image_files):
    left_image_path = os.path.join(left_image_folder, left_image_files[index])
    left_image = cv2.cvtColor(cv2.imread(left_image_path), cv2.COLOR_BGR2RGB)
    return left_image, left_image_path

def process_detection_results(model, left_image, object_class, roi=None, id_state_dict=None, total_enter=None, total_leave=None, index=None):
    names = model.names
    bbox_coordinates, bboxes_tracker, frame_copy = get_bounding_box_center_frame(
        left_image, model, names, object_class, roi, id_state_dict, total_enter, total_leave
    )
    return bbox_coordinates, bboxes_tracker, frame_copy

def process_pipeline(data_path, drive, output_folder, model, infer_transform, object_class=['person']):
    if drive.endswith(('.mp4', '.avi', '.mov', '.mkv')):
        cap = cv2.VideoCapture(drive)
        if not cap.isOpened():
            print("无法打开视频文件")
            return

        ret, first_frame = cap.read()
        if not ret:
            print("无法读取视频第一帧")
            cap.release()
            return
        roi = select_roi(first_frame, "Please select ROI")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        id_state_dict = {}
        total_enter = [0]
        total_leave = [0]

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 使用更可靠的编码器
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(os.path.join(output_folder, 'output.avi'), fourcc, fps, (w, h))
        if not out.isOpened():
            print("VideoWriter 初始化失败，尝试 MJPG 编码器")
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            out = cv2.VideoWriter(os.path.join(output_folder, 'output.avi'), fourcc, fps, (w, h))

        print("开始处理视频帧...")
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            print(f"帧 {frame_idx}: ret={ret}, frame is None={frame is None}")
            frame_idx += 1
            if not ret or frame is None:
                break
            _, _, frame_copy = process_detection_results(
                model, frame, object_class, roi, id_state_dict, total_enter, total_leave
            )
            # 确保尺寸一致
            print(f"Frame shape: {frame_copy.shape}, dtype: {frame_copy.dtype}")
            print(f"VideoWriter expected size: ({w}, {h})")
            if frame_copy.shape[1] != w or frame_copy.shape[0] != h:
                print("尺寸不匹配！")
            if len(frame_copy.shape) != 3 or frame_copy.shape[2] != 3:
                print("不是三通道彩色图像！")
            if frame_copy.dtype != np.uint8:
                print("数据类型不是 uint8！")
            if frame_copy.shape[1] != w or frame_copy.shape[0] != h:
                frame_copy = cv2.resize(frame_copy, (w, h))
            out.write(frame_copy)

        cap.release()
        out.release()
        cv2.destroyAllWindows()
        print(f"视频保存成功：{os.path.join(output_folder, 'output.avi')}")
        return

    # 处理图像序列（KITTI风格）
    left_image_folder, left_image_files = load_image_pairs(data_path, drive)

    # 读取第一张图让用户选择ROI
    first_left, _ = display_image_pair(0, left_image_folder, left_image_files)
    roi = select_roi(first_left, "Please select ROI, press ENTER or SPACE to confirm")

    # 初始化状态和计数器
    id_state_dict = {}
    total_enter = [0]
    total_leave = [0]

    for index, image_file in enumerate(tqdm(left_image_files)):
        left_image, left_image_path = display_image_pair(index, left_image_folder, left_image_files)
        bbox_coordinates, bboxes_tracker, frame_copy = process_detection_results(
            model, left_image, object_class, roi, id_state_dict, total_enter, total_leave, index
        )
        output_file = os.path.join(output_folder, f"processed_{image_file}")
        cv2.imwrite(output_file, frame_copy[:, :, ::-1])
        print(f"Processed image saved: {output_file}")

    cv2.destroyAllWindows()

if __name__ == '__main__':
    data_path = ''
    drive = str(SCRIPT_DIR / "video" / "00_26_00-00_26_15.mp4")
    output_folder = str(SCRIPT_DIR / "outputs" / f"roi_{MODEL_MODE}")
    os.makedirs(output_folder, exist_ok=True)
    print(f"Model mode: {MODEL_MODE}")
    print(f"Model path: {PERSON_MODEL_PATH}")
    print(f"Video path: {drive}")
    print(f"Output folder: {output_folder}")
    model = YOLO(str(PERSON_MODEL_PATH))

    normal_mean_var = {'mean': [0.485, 0.456, 0.406],
                       'std': [0.229, 0.224, 0.225]}
    infer_transform = transforms.Compose([transforms.ToTensor(),
                                          transforms.Normalize(**normal_mean_var)])

    process_pipeline(data_path, drive, output_folder, model, infer_transform)
