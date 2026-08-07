import cv2
from ultralytics import YOLO
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import time
import threading
import queue
from collections import defaultdict
from loguru import logger
import configparser
import ast


class Person:
    """
    算人數實作
    :param pt_location: 權重檔位置
    :param video_path: 攝影機rtsp，或影片位置
    """
    def __init__(self, pt_location: str, video_path: str, ini_location: str):
        self.config = configparser.ConfigParser()
        self.ini_location = ini_location
        self.pt_location = pt_location
        self.video_path = video_path
        self.running_time = time.time()
        self.start_time = datetime.now()
        self.classname = self.__class__.__name__
        self.receivedframe = queue.Queue(maxsize=1)
        self.cap = None
        self.lockclick = False
        self.clickarea = self.read_config()

    def read_config(self) -> list:
        self.config.read(self.ini_location)
        try:
            result = self.config.get("Person","lockarea")
            result = ast.literal_eval(result)
            if len(result) > 0:
                self.lockclick = True
            return result
        except Exception:
            return list()

    def mouse_callback(self, event, x, y, flags, param):
        """滑鼠回調函數，處理滑鼠事件"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clickarea.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.lockclick = True
            with open(self.ini_location, 'w') as configfile:
                self.config["Person"]= {"lockarea": f"{self.clickarea}"}
                self.config.write(configfile)
        elif event == cv2.EVENT_MBUTTONDOWN:
            self.clickarea = list()
            self.lockclick = False
            with open(self.ini_location, 'w') as configfile:
                self.config["Person"]= {"lockarea": f"{self.clickarea}"}
                self.config.write(configfile)

    @staticmethod
    def put_text(frame, text, xy=(50, 50)):
        """
        加中文字
        """
        cv2_im = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(cv2_im)

        draw = ImageDraw.Draw(pil_im)
        font = ImageFont.truetype("fonts/msyh.ttc", 30, encoding="utf-8")
        draw.text(xy, text, (0, 255, 255), font=font)

        cv2_text_im = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)

        return cv2_text_im

    def receive_frame(self) -> None:
        import os
        # 強制使用 TCP 傳輸，避免 UDP 丟包引發的卡頓與花屏
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        self.cap = cv2.VideoCapture(self.video_path, cv2.CAP_FFMPEG)
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if success:
                # 確保佇列中永遠只有最新的一影格
                if self.receivedframe.full():
                    try:
                        self.receivedframe.get_nowait()
                    except queue.Empty:
                        pass
                self.receivedframe.put(frame)
            else:
                time.sleep(0.01)
            print(f"抓取影像緩存frame數 {self.receivedframe.qsize()}")

    def detect(self) -> None:

        model = YOLO(self.pt_location)
        countTimer = datetime.fromtimestamp(0)

        # Store the track history
        track_history = defaultdict(lambda: [])

        cv2.namedWindow('PersonDetect')
        cv2.setMouseCallback('PersonDetect', self.mouse_callback)

        while True:
            # if self._isread:
            frame = self.receivedframe.get()
            if frame is not None:
                frame = cv2.resize(frame, (840, 640), interpolation=cv2.INTER_AREA)
                # Run YOLOv8 inference on the frame
                results = model.track(frame, device=0, classes=0, persist=True)
                try:
                    # Get the boxes and track IDs
                    boxes = results[0].boxes.xywh.cpu()
                    track_ids = results[0].boxes.id.int().cpu().tolist()
                except AttributeError as error:
                #    print(f"Error: {error}")
                    continue

                # Visualize the results on the frame
                annotated_frame = results[0].plot()

                nowTimer = datetime.now()
                filename = str(nowTimer.strftime("%Y%m%d%H%M%S"))
                period = nowTimer - countTimer

                # Plot Mouse action
                if len(self.clickarea) != 0:
                    for i in self.clickarea:
                        cv2.circle(annotated_frame, i, 1, (255, 0, 0), 5)
                    if self.lockclick == True:
                        # Convert each point to a NumPy array with data type CV_32S
                        points_np = np.array(self.clickarea, dtype=np.int32)
                        # Reshape the array to have dimensions (number_of_points, 1, 2)
                        points_np = points_np.reshape((-1, 1, 2))
                        cv2.polylines(annotated_frame, [points_np], isClosed=True, color=(255, 0, 0), thickness=4)

                # Plot the tracks
                ppl_in_area = 0
                ppl_out_area = 0
                for box, track_id in zip(boxes, track_ids):
                    x, y, w, h = box
                    if len(self.clickarea) != 0 and self.lockclick == True:
                        flag = cv2.pointPolygonTest(points_np, (int(x), int(y)), False)
                        if flag >= 0:
                            ppl_in_area += 1
                        else:
                            ppl_out_area += 1
                    track = track_history[track_id]
                    track.append((float(x), float(y)))  # x, y center point
                    if len(track) > 30:  # retain 90 tracks for 90 frames
                        track.pop(0)

                        # Draw the tracking lines
                        points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                        cv2.polylines(annotated_frame, [points], isClosed=False, color=(255, 0, 255),
                                      thickness=2)
                annotated_frame = self.put_text(annotated_frame, f"區域內人數 {ppl_in_area}人", (50, 85))
                annotated_frame = self.put_text(annotated_frame, f"區域外人數 {ppl_out_area}人", (50, 120))
                annotated_frame = self.put_text(annotated_frame, f"現在人數 {len(track_ids)} 人")
                # print(f"辨識緩存影像，緩存數 {self.receivedframe.qsize()}")

                # Save pic per 60 secs
                if period.seconds > 60 and len(track_ids) > 0:
                    countTimer = datetime.now()
                    # cv2.imwrite(f'./jpgs/Person/origin/{filename}.jpg', frame)
                    # cv2.imwrite(f'./jpgs/Person/detected/{filename}.jpg', annotated_frame)

                # 显示带注释的帧
                cv2.imshow("PersonDetect", annotated_frame)
                # 如果按下'q'则中断循环
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                continue

        # Release the video capture object and close the display window
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()

    def run(self):
        logger.info(f"連接攝影機中，開始辨識")
        frame_receiver = threading.Thread(target=self.receive_frame, daemon=True)
        run_detect = threading.Thread(target=self.detect, daemon=True)
        frame_receiver.start()
        run_detect.start()
        frame_receiver.join()
        run_detect.join()

