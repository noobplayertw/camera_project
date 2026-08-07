# Ultralytics YOLO 🚀, AGPL-3.0 license
# 國父紀念館_2-7 優化修復版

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
from Sender import MultiprocessRabbitMQSender


current_region = None
counting_regions = [
    {
        "name": "YOLOv8 Polygon Region",
        "polygon": Polygon([(425, 225), (433, 637), (836, 639), (838, 314), (755, 235), (653, 233)]),
        "counts": 0,
        "dragging": False,
        "region_color": (112, 255, 255),
        "text_color": (0, 0, 255),
    },
    {
        "name": "YOLOv8 Rectangle Region",
        "polygon": Polygon([(425, 226), (430, 637), (6, 636), (2, 264), (15, 251)]),
        "counts": 0,
        "dragging": False,
        "region_color": (255, 117, 188),
        "text_color": (255, 255, 255),
    },
]

# 預先將 Polygon 轉為 OpenCV pointPolygonTest 使用的 numpy 陣列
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
    track_history = defaultdict(list)  # 修復 1：區域變數
    count_message = MultiprocessRabbitMQSender(num_workers=3)

    if not device:
        device = "0" if torch.cuda.is_available() else "cpu"

    model = YOLO(f"{weights}")
    names = model.model.names

    source_input = int(source) if str(source).isdigit() else source
    if isinstance(source_input, int) or (isinstance(source_input, str) and source_input.startswith("/dev/video")):
        videocapture = cv2.VideoCapture(source_input, cv2.CAP_V4L2)
    else:
        videocapture = cv2.VideoCapture(source_input)

    # 設置緩衝區為 1，避免影格積壓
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
        video_writer = cv2.VideoWriter(str(save_dir / f"{stem_name}.mp4"), fourcc, fps, (frame_width, frame_height))

    with torch.no_grad():
        while videocapture.isOpened():
            success, frame = videocapture.read()
            direction_counts = {"Up": 0, "Down": 0, "Left": 0, "Right": 0}
            if not success:
                break
            frame = cv2.resize(frame, (840, 640), interpolation=cv2.INTER_AREA)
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

                    # 修復 3：改用 cv2.pointPolygonTest
                    for region in counting_regions:
                        if cv2.pointPolygonTest(region["polygon_np"], bbox_center, False) >= 0:
                            region["counts"] += 1

                # 修復 1：清理舊 track_id
                if vid_frame_count % 150 == 0:
                    current_ids = set(track_ids)
                    expired_keys = [k for k in track_history.keys() if k not in current_ids]
                    for k in expired_keys:
                        del track_history[k]

            # 修復 2：清理垃圾與 GPU 快取
            if vid_frame_count % 300 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            counts = {}
            frames = {}
            for region in counting_regions:
                region_label = str(region["counts"])
                region_color = region["region_color"]
                region_text_color = region["text_color"]

                polygon_coords = region["polygon_np"]
                centroid_x, centroid_y = int(region["polygon"].centroid.x), int(region["polygon"].centroid.y)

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
                    frame, region_label, (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, 3, region_text_color, line_thickness
                )
                cv2.polylines(frame, [polygon_coords], isClosed=True, color=region_color, thickness=region_thickness)

                if region_color == (112, 255, 255):
                    counts['dajudanR'] = region_label
                if region_color == (255, 117, 188):
                    counts['dajudanM'] = region_label

            frames['dajudanRframe'] = frame
            count_message.process_messages(frames, counts)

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
    count_message.close()


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="./weights/best_person.pt", help="initial weights path")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--source", type=str, required=True, help="video file path or webcam index (e.g. 0)")
    parser.add_argument("--view-img", action="store_true", help="show results")
    parser.add_argument("--save-img", action="store_true", help="save results")
    parser.add_argument("--exist-ok", action="store_true", help="existing project/name ok, do not increment")
    parser.add_argument("--classes", nargs="+", type=int, help="filter by class: --classes 0, or --classes 0 2 3")
    parser.add_argument("--line-thickness", type=int, default=2, help="bounding box thickness")
    parser.add_argument("--track-thickness", type=int, default=2, help="Tracking line thickness")
    parser.add_argument("--region-thickness", type=int, default=4, help="Region thickness")
    return parser.parse_args()


if __name__ == "__main__":
    opt = parse_opt()
    run(**vars(opt))
