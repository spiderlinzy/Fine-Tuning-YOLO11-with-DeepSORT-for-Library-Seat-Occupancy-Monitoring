# main_ui.py 完整文件
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
from PIL import Image, ImageTk
import threading
import time
from datetime import datetime
import numpy as np
import os
from ultralytics import YOLO

# 统一复用roi_enter_exit全套检测跟踪逻辑
import roi_enter_exit as roi_logic

def multi_select_roi(frame, window_name="Select multiple seat ROI, ESC finish"):
    """多次框选多个座位ROI，底层调用roi_logic.select_roi"""
    rois = []
    temp_frame = frame.copy()
    while True:
        roi = roi_logic.select_roi(temp_frame, window_name)
        if roi is None:
            break
        x, y, w, h = roi
        rois.append((x, y, w, h))
        # 绘制已选区域
        cv2.rectangle(temp_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(temp_frame, f"Seat{len(rois)-1}", (x+5, y+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return rois


class SeatMonitorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Multi Seat Person In-Out Detection System")
        self.root.geometry("1400x850")

        self.model = YOLO(str(roi_logic.PERSON_MODEL_PATH))

        # 视频资源
        self.video_path = None
        self.cap = None
        self.video_fps = 30
        self.video_w = 0
        self.video_h = 0

        # 座位ROI数据：每个座位独立计数与状态
        self.seat_roi_info = []
        self.current_frame = None
        self.is_running = False
        self.is_paused = False
        self.thread = None

        # 绘制颜色 BGR
        self.color_map = {
            "empty": (255, 0, 0),
            "occupied": (0, 255, 0),
            "person": (0, 255, 0)
        }
        self._setup_ui()
        self.add_log("System ready, please import video file")

    def _setup_ui(self):
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 左侧视频画布
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.video_canvas = tk.Canvas(left_frame, bg='#2b2b2b', width=900, height=650)
        self.video_canvas.pack(fill=tk.BOTH, expand=True)
        self.video_canvas.create_text(450, 325, text="Import video first\nClick Import Video button",
                                      fill='white', font=('Arial', 20), tags="tip")

        # 右侧控制面板
        right_frame = ttk.Frame(main_frame, width=360)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        right_frame.pack_propagate(False)

        ttk.Label(right_frame, text="🎬 Video Control Panel", font=('Arial', 16, 'bold')).pack(pady=(0, 10))

        # 1. 视频导入区域
        file_frame = ttk.LabelFrame(right_frame, text="Video Import", padding=10)
        file_frame.pack(fill=tk.X, pady=(0, 10))
        ttk.Button(file_frame, text="Import Local Video", command=self.load_video).pack(fill=tk.X)
        self.video_path_label = ttk.Label(file_frame, text="No video selected", wraplength=330)
        self.video_path_label.pack(pady=(5, 0))

        # 2. ROI座位框选
        roi_frame = ttk.LabelFrame(right_frame, text="Seat ROI Setting", padding=10)
        roi_frame.pack(fill=tk.X, pady=(0, 10))
        self.select_roi_btn = ttk.Button(roi_frame, text="Select Seat ROI",
                                         command=self.select_seat_roi, state=tk.DISABLED)
        self.select_roi_btn.pack(fill=tk.X)
        self.roi_count_label = ttk.Label(roi_frame, text="Selected seats: 0")
        self.roi_count_label.pack(pady=(5, 0))

        # 3. 播放控制
        play_frame = ttk.LabelFrame(right_frame, text="Play Control", padding=10)
        play_frame.pack(fill=tk.X, pady=(0, 10))
        btn_row1 = ttk.Frame(play_frame)
        btn_row1.pack(fill=tk.X)
        self.start_btn = ttk.Button(btn_row1, text="Start Play", command=self.start_play, state=tk.DISABLED)
        self.start_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.pause_btn = ttk.Button(btn_row1, text="Pause", command=self.pause_play, state=tk.DISABLED)
        self.pause_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.stop_btn = ttk.Button(play_frame, text="Stop Video", command=self.stop_play, state=tk.DISABLED)
        self.stop_btn.pack(fill=tk.X, pady=(5, 0))

        # 4. 实时统计面板
        stat_frame = ttk.LabelFrame(right_frame, text="Global Statistics", padding=10)
        stat_frame.pack(fill=tk.X, pady=(0, 10))
        self.stat_text = tk.Text(stat_frame, height=6, width=35, font=('Consolas', 9))
        self.stat_text.pack(fill=tk.BOTH)

        # 5. 运行日志
        log_frame = ttk.LabelFrame(right_frame, text="Run Log", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(log_frame, height=10, width=35, font=('Consolas', 9))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(self.log_text, command=self.log_text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scroll.set)

    def add_log(self, msg):
        t = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{t}] {msg}\n")
        self.log_text.see(tk.END)

    def update_global_stat(self):
        """刷新右侧统计文本"""
        self.stat_text.delete(1.0, tk.END)
        if len(self.seat_roi_info) == 0:
            self.stat_text.insert(tk.END, "No seat ROI\nPlease select seat area first")
            return
        total_in = 0
        total_out = 0
        occupy_cnt = 0
        for idx, seat in enumerate(self.seat_roi_info):
            in_num = seat["enter"]
            out_num = seat["leave"]
            state = "Occupied" if seat["has_person"] else "Empty"
            if seat["has_person"]:
                occupy_cnt += 1
            total_in += in_num
            total_out += out_num
            line = f"Seat{idx} | In:{in_num} Out:{out_num} | {state}\n"
            self.stat_text.insert(tk.END, line)
        self.stat_text.insert(tk.END, f"\nSummary: Total In {total_in} Total Out {total_out} Occupied {occupy_cnt}/{len(self.seat_roi_info)}")

    def load_video(self):
        path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")]
        )
        if not path:
            return
        self.video_path = path
        self.video_path_label.config(text=os.path.basename(path))
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open video")
            self.cap = None
            return
        self.video_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.video_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.video_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.add_log(f"Load video: {os.path.basename(path)} | Res {self.video_w}×{self.video_h} FPS:{self.video_fps}")
        # 启用框选按钮
        self.select_roi_btn.config(state=tk.NORMAL)
        # 清空旧座位数据
        self.seat_roi_info.clear()
        self.roi_count_label.config(text="Selected seats: 0")
        self.update_global_stat()

    def select_seat_roi(self):
        if self.cap is None:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, first_frame = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "Read first frame failed")
            return
        roi_list = multi_select_roi(first_frame)
        if len(roi_list) == 0:
            messagebox.showinfo("Tip", "No seat selected")
            return
        # 初始化每个座位独立计数与状态字典
        self.seat_roi_info.clear()
        for roi in roi_list:
            self.seat_roi_info.append({
                "roi": roi,
                "enter": 0,
                "leave": 0,
                "id_state": {},
                "has_person": False
            })
        self.roi_count_label.config(text=f"Selected seats: {len(self.seat_roi_info)}")
        self.add_log(f"Finish seat ROI selection, total {len(roi_list)} seats")
        self.update_global_stat()
        self.start_btn.config(state=tk.NORMAL)

    def start_play(self):
        if self.is_running:
            self.is_paused = False
            self.add_log("Resume play")
            return
        self.is_running = True
        self.is_paused = False
        self.start_btn.config(state=tk.DISABLED)
        self.pause_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.NORMAL)
        self.add_log("Video start, run person detection & tracking")
        self.thread = threading.Thread(target=self.video_loop, daemon=True)
        self.thread.start()

    def pause_play(self):
        if not self.is_running:
            return
        self.is_paused = not self.is_paused
        if self.is_paused:
            self.pause_btn.config(text="Resume")
            self.add_log("Video paused")
        else:
            self.pause_btn.config(text="Pause")
            self.add_log("Resume play")

    def stop_play(self):
        self.is_running = False
        self.is_paused = False
        self.start_btn.config(state=tk.NORMAL)
        self.pause_btn.config(state=tk.DISABLED, text="Pause")
        self.stop_btn.config(state=tk.DISABLED)
        self.add_log("Video stopped")
        self.video_canvas.delete("all")
        self.video_canvas.create_text(450, 325, text="Play Stopped", fill='white', font=('Arial', 20), tags="tip")

    def process_frame(self, frame):
        frame_copy = frame.copy()
        # 1. 调用roi_enter_exit原生YOLO推理，参数完全统一
        results = self.model(frame, conf=roi_logic.DETECTION_CONF,
                             classes=roi_logic.PERSON_CLASS_IDS, verbose=False)
        bboxes = []
        for res in results:
            for r in res.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = r
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                cls_id = int(class_id)
                if cls_id in roi_logic.PERSON_CLASS_IDS and score > roi_logic.DETECTION_CONF:
                    bboxes.append((x1, y1, x2, y2, cls_id, score))

        # 2. 原生DeepSort跟踪，彻底解决张量size报错
        track_results = roi_logic.update_tracker(bboxes, frame_copy)

        # 重置所有座位占用标记
        for seat in self.seat_roi_info:
            seat["has_person"] = False

        # 3. 遍历所有跟踪行人，判断进出每个座位ROI
        for track in track_results:
            x1, y1, x2, y2, _, track_id = map(int, track)
            # 绘制行人框与ID
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), self.color_map["person"], 2)
            cv2.putText(frame_copy, f"ID:{track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_map["person"], 1)
            # 几何中心，和roi_enter_exit逻辑完全一致
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            for seat in self.seat_roi_info:
                xr, yr, wr, hr = seat["roi"]
                in_roi = (xr <= cx <= xr + wr) and (yr <= cy <= yr + hr)
                prev_in = seat["id_state"].get(track_id, False)

                # 进出计数逻辑1:1复刻roi_enter_exit
                if in_roi and not prev_in:
                    seat["enter"] += 1
                elif not in_roi and prev_in:
                    seat["leave"] += 1
                seat["id_state"][track_id] = in_roi
                if in_roi:
                    seat["has_person"] = True

        # 4. 绘制每个座位框与统计文字（英文无问号）
        for idx, seat in enumerate(self.seat_roi_info):
            xr, yr, wr, hr = seat["roi"]
            in_cnt = seat["enter"]
            out_cnt = seat["leave"]
            state_text = "Occupied" if seat["has_person"] else "Empty"
            draw_color = self.color_map["occupied"] if seat["has_person"] else self.color_map["empty"]
            cv2.rectangle(frame_copy, (xr, yr), (xr + wr, yr + hr), draw_color, 2)
            info = f"S{idx} In:{in_cnt} Out:{out_cnt} {state_text}"
            cv2.putText(frame_copy, info, (xr + 3, yr + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, draw_color, 1)

        self.update_global_stat()
        return frame_copy

    def video_loop(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while self.is_running:
            if self.is_paused:
                time.sleep(0.05)
                continue
            ret, frame = self.cap.read()
            if not ret:
                self.add_log("Video playback finished")
                self.stop_play()
                break
            frame_start = time.time()
            vis_frame = self.process_frame(frame)
            self.current_frame = vis_frame
            # 主线程刷新UI画布
            self.root.after(0, self._update_canvas, vis_frame)
            # 动态帧率控制
            cost = time.time() - frame_start
            sleep_dur = max(0.001, 1.0 / self.video_fps - cost)
            time.sleep(sleep_dur)

    def _update_canvas(self, frame):
        try:
            cw = self.video_canvas.winfo_width()
            ch = self.video_canvas.winfo_height()
            if cw < 10:
                cw = 900
            if ch < 10:
                ch = 650
            h, w = frame.shape[:2]
            scale = min(cw / w, ch / h)
            nw, nh = int(w * scale), int(h * scale)
            resized = cv2.resize(frame, (nw, nh))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(img)
            self.video_canvas.delete("all")
            off_x = (cw - nw) // 2
            off_y = (ch - nh) // 2
            self.video_canvas.create_image(off_x, off_y, anchor=tk.NW, image=imgtk)
            self.video_canvas.image = imgtk
        except Exception as e:
            print(f"Canvas update error: {e}")

    def capture_screenshot(self):
        if self.current_frame is None:
            messagebox.showinfo("Tip", "No frame, start monitor first")
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.png"
        cv2.imwrite(filename, self.current_frame)
        self.add_log(f"Screenshot saved: {filename}")
        messagebox.showinfo("Capture", f"Saved as {filename}")


def main():
    root = tk.Tk()
    app = SeatMonitorUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
