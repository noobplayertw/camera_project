# Ultralytics YOLO 🚀, AGPL-3.0 license
# Linux / Jetson Orin 優化版本（已修復記憶體洩漏與 Swap 爆發問題）

import argparse
import gc
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely.geometry import Polygon

from ultralytics import YOLO
from ultralytics.utils.files import increment_path
from ultralytics.utils.plotting import Annotator, colors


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

# 預先將 Polygon 轉為 OpenCV pointPolygonTest 使用的 numpy 陣列 (節省 Shapely 開銷)
for region in counting_regions:
    region["polygon_np"] = np.array(region["polygon"].exterior.coords, dtype=np.int32)


def mouse_callback(event, x, y, flags, param):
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
            current_region["polygon_np"] = np.array(current_region["polygon"].exterior.coords, dtype=np.int32)
            current_region["offset_x"] = x
            current_region["offset_y"] = y

    elif event == cv2.EVENT_LBUTTONUP:
        if current_region is not None and current_region["dragging"]:
            current_region["dragging"] = False


def open_webcam(source):
    if str(source).isdigit():
        candidates = [int(source)]
        if int(source) == 0:
            candidates.append(1)
    elif isinstance(source, str) and source.startswith("/dev/video"):
        try:
            idx = int(source.replace("/dev/video", ""))
            candidates = [idx, 1 - idx] if idx in (0, 1) else [idx]
        except ValueError:
            candidates = [source]
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"[ERROR] 無法開啟影片檔案：{source}")
        return cap, str(source)

    for dev_idx in candidates:
        print(f"[INFO] 嘗試開啟 /dev/video{dev_idx} (CAP_V4L2)...")
        cap = cv2.VideoCapture(dev_idx, cv2.CAP_V4L2)

        if not cap.isOpened():
            print(f"[WARN] /dev/video{dev_idx} 無法開啟，跳過。")
            cap.release()
            continue

        # 限制緩衝區為 1，防止影格積壓洩漏記憶體
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        mjpg_code = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, mjpg_code)

        ret, frame = cap.read()
        if ret and frame is not None:
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[INFO] 成功以 MJPG 開啟 /dev/video{dev_idx}，解析度 {actual_w}x{actual_h}")
            return cap, f"/dev/video{dev_idx}"

        print(f"[WARN] MJPG 格式失敗，嘗試 YUYV...")
        cap.release()
        cap = cv2.VideoCapture(dev_idx, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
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

    raise RuntimeError("[ERROR] 所有候選 webcam 裝置均無法開啟！")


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
    vid_frame_count = 0
    # 修復 1：將 track_history 改為區域變數
    track_history = defaultdict(list)

    if not device:
        device = "0" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] 自動選擇運算裝置：{'CUDA GPU' if device == '0' else 'CPU'}")

    print(f"[INFO] 載入模型：{weights}")
    model = YOLO(f"{weights}")
    names = model.model.names

    videocapture, source_desc = open_webcam(source)

    frame_width  = int(videocapture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(videocapture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(videocapture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    print(f"[INFO] 來源：{source_desc}，尺寸：{frame_width}x{frame_height}，FPS：{fps}")

    video_writer = None
    if save_img:
        save_dir = increment_path(Path("ultralytics_rc_output") / "exp", exist_ok)
        save_dir.mkdir(parents=True, exist_ok=True)
        stem_name = f"webcam_{source_desc.replace('/', '_')}" if str(source).isdigit() or str(source).startswith("/dev/") else Path(str(source)).stem
        video_writer = cv2.VideoWriter(
            str(save_dir / f"{stem_name}.mp4"), fourcc, fps, (840, 640)
        )

    # 推理時關閉 Autograd
    with torch.no_grad():
        while videocapture.isOpened():
            success, frame = videocapture.read()

            direction_counts = {"Up": 0, "Down": 0, "Left": 0, "Right": 0}

            if not success:
                print("[WARN] 無法讀取影格，結束。")
                break

            frame = cv2.resize(frame, (840, 640), interpolation=cv2.INTER_AREA)
            vid_frame_count += 1

            # YOLO 追蹤
            results = model.track(frame, persist=True, classes=classes, device=device, verbose=False)

            if results[0].boxes.id is not None:
                boxes     = results[0].boxes.xyxy.cpu()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                clss      = results[0].boxes.cls.cpu().tolist()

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
                        end_point   = track[-1]
                        delta_x = end_point[0] - start_point[0]
                        delta_y = end_point[1] - start_point[1]

                        if abs(delta_x) > abs(delta_y):
                            if delta_x > 0: direction_counts["Right"] += 1
                            else:           direction_counts["Left"]  += 1
                        else:
                            if delta_y > 0: direction_counts["Down"] += 1
                            else:           direction_counts["Up"]   += 1

                    # 修復 3：使用 cv2.pointPolygonTest 代替 Shapely Point (避免 C 擴充記憶體累積)
                    for region in counting_regions:
                        if cv2.pointPolygonTest(region["polygon_np"], bbox_center, False) >= 0:
                            region["counts"] += 1

                # 修復 1：定期清理失效的舊 track_id（防止 track_history 無限膨脹）
                if vid_frame_count % 150 == 0:
                    current_ids = set(track_ids)
                    expired_keys = [k for k in track_history.keys() if k not in current_ids]
                    for k in expired_keys:
                        del track_history[k]

            # 修復 2：定期強制進行垃圾回收與釋放 GPU Cache
            if vid_frame_count % 300 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # ── 繪製區域 ──────────────────────────────────────────────
            for region in counting_regions:
                region_label      = str(region["counts"])
                region_color      = region["region_color"]
                region_text_color = region["text_color"]

                polygon_coords = region["polygon_np"]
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

            y_offset = 30
            for direction, count in direction_counts.items():
                text = f"{direction}: {count}"
                cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                y_offset += 30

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

    if video_writer is not None:
        video_writer.release()
    videocapture.release()
    cv2.destroyAllWindows()
    print("[INFO] 程式結束。")


def parse_opt():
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


if __name__ == "__main__":
    opt = parse_opt()
    run(**vars(opt))
