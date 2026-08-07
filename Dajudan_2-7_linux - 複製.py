# Ultralytics YOLO 🚀, AGPL-3.0 license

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
# from Publish import RabbitMQSender
from Sender import MultiprocessRabbitMQSender


# 國父紀念館_2-7
# video_path = 'rtsp://admin:admin@10.245.12.58/channel1'
# 國父紀念館_4-10
# video_path = 'rtsp://admin:admin@10.245.12.106:554/onvif-media/media.amp?streamprofile=Profile1&audio=0'
# 國父紀念館_2-16
# video_path = 'rtsp://admin:admin@10.245.12.67/channel1'
track_history = defaultdict(list)

current_region = None
counting_regions = [
    {
        "name": "YOLOv8 Polygon Region",
        "polygon": Polygon([(425, 225), (433, 637), (836, 639), (838, 314), (755, 235), (653, 233)]),  # Polygon points
        "counts": 0,
        "dragging": False,
        "region_color": (112, 255, 255),  # BGR Value
        "text_color": (0, 0, 255),  # Region Text Color
    },
    {
        "name": "YOLOv8 Rectangle Region",
        "polygon": Polygon([(425, 226), (430, 637), (6, 636), (2, 264), (15, 251)]),  # Polygon points
        "counts": 0,
        "dragging": False,
        "region_color": (255, 117, 188),  # BGR Value
        "text_color": (255, 255, 255),  # Region Text Color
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

    # Mouse left button down event
    if event == cv2.EVENT_LBUTTONDOWN:
        for region in counting_regions:
            if region["polygon"].contains(Point((x, y))):
                current_region = region
                current_region["dragging"] = True
                current_region["offset_x"] = x
                current_region["offset_y"] = y

    # Mouse move event
    elif event == cv2.EVENT_MOUSEMOVE:
        if current_region is not None and current_region["dragging"]:
            dx = x - current_region["offset_x"]
            dy = y - current_region["offset_y"]
            current_region["polygon"] = Polygon(
                [(p[0] + dx, p[1] + dy) for p in current_region["polygon"].exterior.coords]
            )
            current_region["offset_x"] = x
            current_region["offset_y"] = y

    # Mouse left button up event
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
    """
    Run Region counting on a video using YOLOv8 and ByteTrack.

    Supports movable region for real time counting inside specific area.
    Supports multiple regions counting.
    Regions can be Polygons or rectangle in shape

    Args:
        weights (str): Model weights path.
        source (str): Video file path or camera index (e.g. 0 for webcam).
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
    count_message = MultiprocessRabbitMQSender(num_workers=3)

    # Setup Model & Device
    if not device:
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(f"{weights}")

    # Extract classes names
    names = model.model.names

    # Video setup for Linux & USB Webcam support
    source_input = int(source) if str(source).isdigit() else source
    if isinstance(source_input, int) or (isinstance(source_input, str) and source_input.startswith("/dev/video")):
        videocapture = cv2.VideoCapture(source_input, cv2.CAP_V4L2)
    else:
        videocapture = cv2.VideoCapture(source_input)

    frame_width, frame_height = int(videocapture.get(3)), int(videocapture.get(4))
    fps = int(videocapture.get(5))
    if fps <= 0:
        fps = 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # Output setup
    video_writer = None
    if save_img:
        save_dir = increment_path(Path("ultralytics_rc_output") / "exp", exist_ok)
        save_dir.mkdir(parents=True, exist_ok=True)
        stem_name = f"webcam_{source_input}" if isinstance(source_input, int) else Path(str(source_input)).stem
        video_writer = cv2.VideoWriter(str(save_dir / f"{stem_name}.mp4"), fourcc, fps, (frame_width, frame_height))

    # Iterate over video frames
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
            break
        frame = cv2.resize(frame, (840, 640), interpolation=cv2.INTER_AREA)
        vid_frame_count += 1

        # Extract the results
        results = model.track(frame, persist=True, classes=classes, device=device)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            clss = results[0].boxes.cls.cpu().tolist()

            annotator = Annotator(frame, line_width=line_thickness, example=str(names))

            for box, track_id, cls in zip(boxes, track_ids, clss):
                annotator.box_label(box, str(names[cls]), color=colors(cls, True))
                bbox_center = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2  # Bbox center

                track = track_history[track_id]  # Tracking Lines plot
                track.append((float(bbox_center[0]), float(bbox_center[1])))
                if len(track) > 30:
                    track.pop(0)
                points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [points], isClosed=False, color=colors(cls, True), thickness=track_thickness)

                # --- 方向判斷 ---
                if len(track) > 10:  # 軌跡夠長才判斷
                    start_point = track[0]
                    end_point = track[-1]
                    delta_x = end_point[0] - start_point[0]
                    delta_y = end_point[1] - start_point[1]

                    if abs(delta_x) > abs(delta_y):  # 水平移動
                        if delta_x > 0: direction_counts["Right"] += 1
                        else: direction_counts["Left"] += 1
                    else:  # 垂直移動
                        if delta_y > 0: direction_counts["Down"] += 1
                        else: direction_counts["Up"] += 1
                # --- 方向判斷結束 ---

                # Check if detection inside region
                for region in counting_regions:
                    if region["polygon"].contains(Point((bbox_center[0], bbox_center[1]))):
                        region["counts"] += 1

        # Draw regions (Polygons/Rectangles)
        counts = {}
        frames = {}
        for region in counting_regions:
            region_label = str(region["counts"])
            region_color = region["region_color"]
            region_text_color = region["text_color"]

            polygon_coords = np.array(region["polygon"].exterior.coords, dtype=np.int32)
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
                region_color,
                -1,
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

        # 在畫面上顯示方向統計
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

        for region in counting_regions:  # Reinitialize count for each region
            region["counts"] = 0

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    del vid_frame_count
    if video_writer is not None:
        video_writer.release()
    videocapture.release()
    cv2.destroyAllWindows()
    count_message.close()


def parse_opt():
    """Parse command line arguments."""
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


def main(opt):
    """Main function."""
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
