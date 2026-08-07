# Ultralytics YOLO 🚀, AGPL-3.0 license
# Linux / Jetson Orin 版本
# 變更：
#   - 移除 RabbitMQ (Sender) 相關程式碼
#   - 修正 names 變數未定義的 Bug
#   - 加入 USB Webcam V4L2 自動偵測（MJPEG 優先，fallback YUYV）
#   - 自動嘗試 /dev/video0 → /dev/video1

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.point import Point

from ultralytics import YOLO
from ultralytics.utils.files import increment_path
from ultralytics.utils.plotting import Annotator, colors


track_history = defaultdict(list)

current_region = None
counting_regions = [
    {
        "name": "YOLOv8 Polygon Region",
        "polygon": Polygon([(286, 95), (282, 169), (33, 637), (481, 638), (426, 212), (446, 189), (427, 89)]),
        "counts": 0,
        "dragging": False,
        "region_color": (102, 255, 194),  # BGR Value
        "text_color": (0, 0, 255),
    },
]


def mouse_callback(event, x, y, flags, param):
    """
    Handles mouse events for region manipulation.

    Args:
        event (int): The mouse event type (e.g., cv2.EVENT_LBUTTONDOWN).
        x (int): The x-coordinate of the mouse pointer.
        y (int): The y-coordinate of the mouse pointer.
        flags (int): Additional flags passed by OpenCV.
        param: Additional parameters passed to the callback (not used in this function).

    Global Variables:
        current_region (dict): A dictionary representing the current selected region.

    Mouse Events:
        - LBUTTONDOWN: Initiates dragging for the region containing the clicked point.
        - MOUSEMOVE: Moves the selected region if dragging is active.
        - LBUTTONUP: Ends dragging for the selected region.

    Notes:
        - This function is intended to be used as a callback for OpenCV mouse events.
        - Requires the existence of the 'counting_regions' list and the 'Polygon' class.

    Example:
        >>> cv2.setMouseCallback(window_name, mouse_callback)
    """
    global current_region

    if event == cv2.EVENT_LBUTTONDOWN:
        for region in counting_regions:
            if region["polygon"].contains(Point((x, y))):
                current_region = region
                current_region["dragging"] = True
                current_region["offset_x"] = x
                current_region["offset_y"] = y

    elif event == cv2.EVENT_MOUSEMOVE:
        if current_region is not None and current_region["dragging"]:
            dx = x - current_region["offset_x"]
            dy = y - current_region["offset_y"]
            current_region["polygon"] = Polygon(
                [(p[0] + dx, p[1] + dy) for p in current_region["polygon"].exterior.coords]
            )
            current_region["offset_x"] = x
            current_region["offset_y"] = y

    elif event == cv2.EVENT_LBUTTONUP:
        if current_region is not None and current_region["dragging"]:
            current_region["dragging"] = False


def open_webcam(source):
    """
    開啟 USB Webcam，自動處理 V4L2 格式。
    - 若 source 為數字或 /dev/videoX，使用 CAP_V4L2 後端
    - 優先嘗試 MJPEG 格式（高效能），失敗則 fallback 到 YUYV
    - 若 video0 開啟失敗，自動嘗試 video1

    Returns:
        cap (cv2.VideoCapture): 已成功開啟的 VideoCapture 物件
        source_desc (str): 實際使用的裝置描述
    """
    # 判斷輸入類型
    if str(source).isdigit():
        candidates = [int(source)]
        # 若指定 0 但失敗，自動加試 1
        if int(source) == 0:
            candidates.append(1)
    elif isinstance(source, str) and source.startswith("/dev/video"):
        # 從路徑取裝置號碼，並加入備選
        try:
            idx = int(source.replace("/dev/video", ""))
            candidates = [idx, 1 - idx] if idx in (0, 1) else [idx]
        except ValueError:
            candidates = [source]
    else:
        # 一般影片檔案，直接開啟
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"[ERROR] 無法開啟影片檔案：{source}")
        return cap, str(source)

    # 嘗試各候選裝置
    for dev_idx in candidates:
        print(f"[INFO] 嘗試開啟 /dev/video{dev_idx} (CAP_V4L2)...")
        cap = cv2.VideoCapture(dev_idx, cv2.CAP_V4L2)

        if not cap.isOpened():
            print(f"[WARN] /dev/video{dev_idx} 無法開啟，跳過。")
            cap.release()
            continue

        # 嘗試設定解析度
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # 優先嘗試 MJPEG（效能較好）
        mjpg_code = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, mjpg_code)

        ret, frame = cap.read()
        if ret and frame is not None:
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[INFO] 成功以 MJPG 開啟 /dev/video{dev_idx}，解析度 {actual_w}x{actual_h}")
            return cap, f"/dev/video{dev_idx}"

        # MJPEG 失敗，改用 YUYV
        print(f"[WARN] MJPG 格式失敗，嘗試 YUYV...")
        cap.release()
        cap = cv2.VideoCapture(dev_idx, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        yuyv_code = cv2.VideoWriter_fourcc(*"YUYV")
        cap.set(cv2.CAP_PROP_FOURCC, yuyv_code)

        ret, frame = cap.read()
        if ret and frame is not None:
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[INFO] 成功以 YUYV 開啟 /dev/video{dev_idx}，解析度 {actual_w}x{actual_h}")
            return cap, f"/dev/video{dev_idx}"

        print(f"[WARN] /dev/video{dev_idx} YUYV 也失敗，跳過。")
        cap.release()

    raise RuntimeError(
        "[ERROR] 所有候選 webcam 裝置均無法開啟！\n"
        "請執行 v4l2-ctl --list-devices 確認裝置路徑，\n"
        "然後用 --source /dev/videoX 指定正確的裝置。"
    )


def run(
    weights="yolov8n.pt",
    source=None,
    device="cpu",
    Steam=True,
    view_img=False,
    save_img=False,
    exist_ok=False,
    classes=None,
    line_thickness=8,
    track_thickness=2,
    region_thickness=3,
):
    """
    Run Region counting on a video using YOLOv8 and ByteTrack.
    Linux / Jetson Orin 版本（無 RabbitMQ）。

    Args:
        weights (str): Model weights path.
        source (str): Video file path or webcam index (e.g. 0) or /dev/videoX.
        device (str): processing device cpu, 0, 1
        view_img (bool): Show results.
        save_img (bool): Save results.
        exist_ok (bool): Overwrite existing files.
        classes (list): classes to detect and track
        line_thickness (int): Bounding box thickness.
        track_thickness (int): Tracking line thickness
        region_thickness (int): Region thickness.
    """
    vid_frame_count = 0

    # ── 自動選擇裝置 ─────────────────────────────────────────────
    if not device:
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
            print(f"[INFO] 自動選擇運算裝置：{'CUDA GPU' if device == '0' else 'CPU'}")
        except ImportError:
            device = "cpu"

    # ── 載入模型 ──────────────────────────────────────────────────
    print(f"[INFO] 載入模型：{weights}")
    model = YOLO(f"{weights}")
    names = model.model.names  # ← Bug 修正：取得類別名稱

    # ── 開啟 Webcam / 影片 ────────────────────────────────────────
    videocapture, source_desc = open_webcam(source)

    frame_width  = int(videocapture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(videocapture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(videocapture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    print(f"[INFO] 來源：{source_desc}，尺寸：{frame_width}x{frame_height}，FPS：{fps}")

    # ── 輸出影片設定 ──────────────────────────────────────────────
    video_writer = None
    if save_img:
        save_dir = increment_path(Path("ultralytics_rc_output") / "exp", exist_ok)
        save_dir.mkdir(parents=True, exist_ok=True)
        stem_name = f"webcam_{source_desc.replace('/', '_')}" if str(source).isdigit() or str(source).startswith("/dev/") else Path(str(source)).stem
        video_writer = cv2.VideoWriter(
            str(save_dir / f"{stem_name}.mp4"), fourcc, fps, (840, 640)
        )

    # ── 主迴圈 ────────────────────────────────────────────────────
    while videocapture.isOpened():
        success, frame = videocapture.read()

        # 初始化方向計數器
        direction_counts = {
            "Up": 0,
            "Down": 0,
            "Left": 0,
            "Right": 0,
        }

        if not success:
            print("[WARN] 無法讀取影格，結束。")
            break

        frame = cv2.resize(frame, (840, 640), interpolation=cv2.INTER_AREA)
        vid_frame_count += 1

        # YOLO 追蹤
        results = model.track(frame, persist=True, classes=classes, device=device)

        if results[0].boxes.id is not None:
            boxes     = results[0].boxes.xyxy.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            clss      = results[0].boxes.cls.cpu().tolist()

            annotator = Annotator(frame, line_width=line_thickness, example=str(names))

            for box, track_id, cls in zip(boxes, track_ids, clss):
                annotator.box_label(box, str(names[cls]), color=colors(cls, True))
                bbox_center = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

                track = track_history[track_id]
                track.append((float(bbox_center[0]), float(bbox_center[1])))
                if len(track) > 30:
                    track.pop(0)
                points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [points], isClosed=False, color=colors(cls, True), thickness=track_thickness)

                # ── 方向判斷 ────────────────────────────────────
                if len(track) > 10:
                    start_point = track[0]
                    end_point   = track[-1]
                    delta_x = end_point[0] - start_point[0]
                    delta_y = end_point[1] - start_point[1]

                    if abs(delta_x) > abs(delta_y):
                        if delta_x > 0: direction_counts["Right"] += 1
                        else:           direction_counts["Left"]  += 1
                    else:
                        if delta_y > 0: direction_counts["Down"] += 1
                        else:           direction_counts["Up"]   += 1

                # 區域計數
                for region in counting_regions:
                    if region["polygon"].contains(Point((bbox_center[0], bbox_center[1]))):
                        region["counts"] += 1

        # ── 繪製區域 ──────────────────────────────────────────────
        for region in counting_regions:
            region_label      = str(region["counts"])
            region_color      = region["region_color"]
            region_text_color = region["text_color"]

            polygon_coords = np.array(region["polygon"].exterior.coords, dtype=np.int32)
            centroid_x = int(region["polygon"].centroid.x)
            centroid_y = int(region["polygon"].centroid.y)

            text_size, _ = cv2.getTextSize(
                region_label, cv2.FONT_HERSHEY_DUPLEX, fontScale=3, thickness=line_thickness
            )
            text_x = centroid_x - text_size[0] // 2
            text_y = centroid_y + text_size[1] // 2
            cv2.rectangle(
                frame,
                (text_x - 5, text_y - text_size[1] - 5),
                (text_x + text_size[0] + 5, text_y + 5),
                region_color, -1,
            )
            cv2.putText(
                frame, region_label, (text_x, text_y),
                cv2.FONT_HERSHEY_DUPLEX, 3, region_text_color, line_thickness
            )
            cv2.polylines(frame, [polygon_coords], isClosed=True, color=region_color, thickness=region_thickness)

        # ── 方向統計顯示 ──────────────────────────────────────────
        y_offset = 30
        for direction, count in direction_counts.items():
            text = f"{direction}: {count}"
            cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            y_offset += 30

        # ── 顯示畫面 ──────────────────────────────────────────────
        if view_img:
            if vid_frame_count == 1:
                cv2.namedWindow("Taipei Metro Region Counter Movable")
                cv2.setMouseCallback("Taipei Metro Region Counter Movable", mouse_callback)
            cv2.imshow("Taipei Metro Region Counter Movable", frame)

        if save_img:
            video_writer.write(frame)

        for region in counting_regions:
            region["counts"] = 0

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    del vid_frame_count
    if video_writer is not None:
        video_writer.release()
    videocapture.release()
    cv2.destroyAllWindows()
    print("[INFO] 程式結束。")


def parse_opt():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",          type=str,            default="./weights/best_person.pt", help="模型權重路徑")
    parser.add_argument("--device",           default="",                                help="運算裝置：0=GPU, cpu=CPU（不填自動偵測）")
    parser.add_argument("--source",           type=str, required=True,                  help="來源：webcam 編號(0/1) 或 /dev/videoX 或影片路徑")
    parser.add_argument("--view-img",         action="store_true",                       help="顯示畫面")
    parser.add_argument("--save-img",         action="store_true",                       help="儲存影片")
    parser.add_argument("--exist-ok",         action="store_true",                       help="允許覆蓋已有輸出")
    parser.add_argument("--classes",          nargs="+", type=int,                       help="篩選類別，例如 --classes 0 (人)")
    parser.add_argument("--line-thickness",   type=int, default=2,                       help="邊框粗細")
    parser.add_argument("--track-thickness",  type=int, default=2,                       help="追蹤線粗細")
    parser.add_argument("--region-thickness", type=int, default=4,                       help="區域線粗細")
    return parser.parse_args()


def main(opt):
    """Main function."""
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
