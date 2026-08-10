# Ultralytics YOLO 🚀, AGPL-3.0 license
# 國父紀念館_2-7 優化修復版 (包含已註解的 PostgreSQL 本地儲存預留)

import argparse
import datetime
import gc
import socket
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import requests
import qrcode
import torch
from shapely.geometry import Polygon, Point

from ultralytics import YOLO
from ultralytics.utils.files import increment_path
from ultralytics.utils.plotting import Annotator, colors
# from Sender import MultiprocessRabbitMQSender
from DbSender import MultiprocessMSSQLSender as Sender


current_region = None
counting_regions = []

# 拍照與 QR Code 全域變數
trigger_photo_flag = False
PHOTO_DIR = Path(__file__).resolve().parent / "captured_photos"
PHOTO_BTN_RECT = (10, 585, 160, 630)  # (x1, y1, x2, y2) 預設拍照按鈕位置


def get_local_ip():
    """取得本機區域網路 IP 位址"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def generate_qr_code_cv2(url, size=(180, 180)):
    """將 URL 轉為 OpenCV BGR 格式的 QR Code 圖片"""
    try:
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=8,
            border=2,
        )
        qr.add_data(url)
        qr.make(fit=True)
        qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        qr_np = np.array(qr_img)
        qr_bgr = cv2.cvtColor(qr_np, cv2.COLOR_RGB2BGR)
        return cv2.resize(qr_bgr, size)
    except Exception as e:
        print(f"⚠️ 生成 QR Code 失敗: {e}")
        return None


def init_three_equal_regions(width, height):
    """根據畫面寬高動態生成左(綠)、中(紫)、右(黃)三等份直向區域"""
    w1 = width // 3
    w2 = (width * 2) // 3

    regions = [
        {
            "name": "L",
            "polygon": Polygon([(0, 0), (w1, 0), (w1, height), (0, height)]),
            "counts": 0,
            "dragging": False,
            "region_color": (0, 255, 0),     # 左邊：綠色 (Green, BGR)
            "text_color": (255, 255, 255),
        },
        {
            "name": "M",
            "polygon": Polygon([(w1, 0), (w2, 0), (w2, height), (w1, height)]),
            "counts": 0,
            "dragging": False,
            "region_color": (255, 0, 255),   # 中間：紫色 (Purple, BGR)
            "text_color": (255, 255, 255),
        },
        {
            "name": "R",
            "polygon": Polygon([(w2, 0), (width, 0), (width, height), (w2, height)]),
            "counts": 0,
            "dragging": False,
            "region_color": (0, 255, 255),   # 右邊：黃色 (Yellow, BGR)
            "text_color": (0, 0, 0),
        },
    ]
    for region in regions:
        region["polygon_np"] = np.array(region["polygon"].exterior.coords, dtype=np.int32)
    return regions


def mouse_callback(event, x, y, flags, param):
    global current_region, counting_regions, trigger_photo_flag

    if event == cv2.EVENT_LBUTTONDOWN:
        # 檢查是否點擊拍照按鈕
        bx1, by1, bx2, by2 = PHOTO_BTN_RECT
        if bx1 <= x <= bx2 and by1 <= y <= by2:
            trigger_photo_flag = True
            return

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
            current_region["polygon_np"] = np.array(current_region["polygon"].exterior.coords, dtype=np.int32)
            current_region["offset_x"] = x
            current_region["offset_y"] = y

    elif event == cv2.EVENT_LBUTTONUP:
        if current_region is not None and current_region["dragging"]:
            current_region["dragging"] = False


def run(
    weights="yolov8n.pt",
    source=None,
    device="cpu",
    Steam=True,
    view_img=False,
    save_img=False,
    exist_ok=False,
    classes=None,
    line_thickness=2,
    track_thickness=2,
    region_thickness=4,
    img_width=840,
    img_height=640,
    mirror=False,
):
    global counting_regions, trigger_photo_flag
    mirror_mode = mirror
    vid_frame_count = 0
    track_history = defaultdict(list)

    # 建立照片儲存目錄與 QR Code 狀態變數
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    current_qr_img = None
    qr_display_timer = 0
    # MS SQL 資料庫發送器初始化
    count_message = Sender(num_workers=2)

    # 動態初始化三分區 (依據指定的畫面寬高)
    counting_regions = init_three_equal_regions(img_width, img_height)

    if not device:
        device = "0" if torch.cuda.is_available() else "cpu"

    model = YOLO(f"{weights}")
    names = model.model.names

    source_input = int(source) if str(source).isdigit() else source
    if isinstance(source_input, int) or (isinstance(source_input, str) and source_input.startswith("/dev/video")):
        videocapture = cv2.VideoCapture(source_input, cv2.CAP_V4L2)
    else:
        videocapture = cv2.VideoCapture(source_input)

    videocapture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame_width, frame_height = int(videocapture.get(3)), int(videocapture.get(4))
    fps = int(videocapture.get(5))
    if fps <= 0:
        fps = 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    video_writer = None
    if save_img:
        save_dir = increment_path(Path("ultralytics_rc_output") / "exp", exist_ok)
        save_dir.mkdir(parents=True, exist_ok=True)
        stem_name = f"webcam_{source_input}" if isinstance(source_input, int) else Path(str(source_input)).stem
        video_writer = cv2.VideoWriter(str(save_dir / f"{stem_name}.mp4"), fourcc, fps, (img_width, img_height))

    with torch.no_grad():
        while videocapture.isOpened():
            success, frame = videocapture.read()
            direction_counts = {"Up": 0, "Down": 0, "Left": 0, "Right": 0}
            if not success:
                break
            frame = cv2.resize(frame, (img_width, img_height), interpolation=cv2.INTER_AREA)
            if mirror_mode:
                frame = cv2.flip(frame, 1)
            vid_frame_count += 1

            results = model.track(frame, persist=True, classes=classes, device=device, verbose=False)

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                clss = results[0].boxes.cls.cpu().tolist()

                annotator = Annotator(frame, line_width=line_thickness, example=str(names))

                for box, track_id, cls in zip(boxes, track_ids, clss):
                    annotator.box_label(box, str(names[cls]), color=colors(cls, True))
                    bbox_center = (float(box[0] + box[2]) / 2, float(box[1] + box[3]) / 2)

                    track = track_history[track_id]
                    track.append(bbox_center)
                    if len(track) > 30:
                        track.pop(0)
                    points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [points], isClosed=False, color=colors(cls, True), thickness=track_thickness)

                    if len(track) > 10:
                        start_point = track[0]
                        end_point = track[-1]
                        delta_x = end_point[0] - start_point[0]
                        delta_y = end_point[1] - start_point[1]

                        if abs(delta_x) > abs(delta_y):
                            if delta_x > 0: direction_counts["Right"] += 1
                            else: direction_counts["Left"] += 1
                        else:
                            if delta_y > 0: direction_counts["Down"] += 1
                            else: direction_counts["Up"] += 1

                    for region in counting_regions:
                        if cv2.pointPolygonTest(region["polygon_np"], bbox_center, False) >= 0:
                            region["counts"] += 1

                if vid_frame_count % 150 == 0:
                    current_ids = set(track_ids)
                    expired_keys = [k for k in track_history.keys() if k not in current_ids]
                    for k in expired_keys:
                        del track_history[k]

            if vid_frame_count % 300 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            counts = {}
            for region in counting_regions:
                region_label = str(region["counts"])
                region_color = region["region_color"]
                region_text_color = region["text_color"]

                polygon_coords = region["polygon_np"]
                centroid_x, centroid_y = int(region["polygon"].centroid.x), int(region["polygon"].centroid.y)

                text_size, _ = cv2.getTextSize(
                # 設定count字體
                    region_label, cv2.FONT_HERSHEY_DUPLEX, fontScale=3, thickness=line_thickness
                )
                text_x = centroid_x - text_size[0] // 2
                text_y = centroid_y + text_size[1] // 2
                
                # 畫出數量的文字背景
                cv2.rectangle(
                    frame,
                    (text_x - 5, text_y - text_size[1] - 5),
                    (text_x + text_size[0] + 5, text_y + 5),
                    region_color, -1,
                )
                # 畫出數量的文字
                cv2.putText(
                    frame, region_label, (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, 3, region_text_color, line_thickness
                )
                cv2.polylines(frame, [polygon_coords], isClosed=True, color=region_color, thickness=region_thickness)

                # 記錄各區域的人數
                counts[region["name"]] = region["counts"]

            # 將人數統計寫入 MS SQL 資料庫 (經由背景佇列)
            count_message.process_messages(counts=counts)

            y_offset = 30
            for direction, count in direction_counts.items():
                text = f"{direction}: {count}"
                cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                y_offset += 30

            # 顯示鏡像模式狀態標籤 (右上角)
            mirror_text = f"Mirror: {'ON' if mirror_mode else 'OFF'} [Press 'm']"
            mirror_color = (0, 255, 0) if mirror_mode else (200, 200, 200)
            cv2.putText(frame, mirror_text, (img_width - 240, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mirror_color, 2)

            # 畫出 [ PHOTO ] 拍照按鈕 (左下角)
            btn_x1, btn_y1, btn_x2, btn_y2 = PHOTO_BTN_RECT
            cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), (0, 140, 255), -1)
            cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), (255, 255, 255), 2)
            cv2.putText(frame, "PHOTO [C]", (btn_x1 + 12, btn_y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # 繪製與疊加 QR Code (若在 15 秒顯示時間內)
            if current_qr_img is not None and time.time() < qr_display_timer:
                remaining = int(qr_display_timer - time.time())
                qr_h, qr_w, _ = current_qr_img.shape
                x_off = img_width - qr_w - 10
                y_off = img_height - qr_h - 40
                frame[y_off : y_off + qr_h, x_off : x_off + qr_w] = current_qr_img
                cv2.putText(
                    frame,
                    f"Scan QR to Download! ({remaining}s)",
                    (x_off - 45, y_off - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

            if view_img:
                if vid_frame_count == 1:
                    cv2.namedWindow("Taipei Metro Region Counter Movable", cv2.WINDOW_NORMAL)
                    cv2.setMouseCallback("Taipei Metro Region Counter Movable", mouse_callback)
                cv2.imshow("Taipei Metro Region Counter Movable", frame)

            if save_img:
                video_writer.write(frame)

            for region in counting_regions:
                region["counts"] = 0

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m") or key == ord("M"):
                mirror_mode = not mirror_mode
                print(f"[Info] 鏡像模式切換為: {'開啟 (ON)' if mirror_mode else '關閉 (OFF)'}")
            elif trigger_photo_flag or key in [ord("c"), ord("C"), ord(" ")]:
                trigger_photo_flag = False
                now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                photo_filename = f"photo_{now_str}.jpg"
                photo_path = PHOTO_DIR / photo_filename
                cv2.imwrite(str(photo_path), frame)
                print(f"\n📸 [Photo] 照片已儲存至: {photo_path}")

                # 嘗試向 server.py (FastAPI) 查詢當前公開 Tunnel 網址
                download_url = None
                try:
                    res = requests.get("http://localhost:8000/get_tunnel_url", timeout=0.5)
                    if res.status_code == 200:
                        data = res.json()
                        if data.get("success") and data.get("tunnel_url"):
                            download_url = f"{data['tunnel_url']}/download/{photo_filename}"
                except Exception:
                    pass

                if not download_url:
                    local_ip = get_local_ip()
                    download_url = f"http://{local_ip}:8000/download/{photo_filename}"

                print(f"🔗 [Photo] 下載連結: {download_url}")
                current_qr_img = generate_qr_code_cv2(download_url, size=(180, 180))
                qr_display_timer = time.time() + 15

    if video_writer is not None:
        video_writer.release()
    videocapture.release()
    cv2.destroyAllWindows()
    
    count_message.close()


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="./weights/best_person.pt", help="initial weights path")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--source", type=str, required=True, help="video file path or webcam index (e.g. 0)")
    parser.add_argument("--view-img", action="store_true", help="show results")
    parser.add_argument("--view", dest="view_img", action="store_true", help="alias for --view-img")
    parser.add_argument("--save-img", action="store_true", help="save results")
    parser.add_argument("--exist-ok", action="store_true", help="existing project/name ok, do not increment")
    parser.add_argument("--classes", nargs="+", type=int, help="filter by class: --classes 0, or --classes 0 2 3")
    parser.add_argument("--line-thickness", type=int, default=2, help="bounding box thickness")
    parser.add_argument("--track-thickness", type=int, default=2, help="Tracking line thickness")
    parser.add_argument("--region-thickness", type=int, default=4, help="Region border thickness")
    parser.add_argument("--img-width", type=int, default=840, help="image resize width")
    parser.add_argument("--img-height", type=int, default=640, help="image resize height")
    parser.add_argument("--mirror", action="store_true", help="enable mirror mode (horizontal flip)")
    return parser.parse_args()


if __name__ == "__main__":
    opt = parse_opt()
    run(**vars(opt))

