import datetime
import cv2
from ultralytics import YOLO
import time
from PIL import Image, ImageDraw, ImageFont
import numpy
from loguru import logger
import os
import threading
import base64
import requests


def check_area(rect1: tuple, rect2: tuple) -> bool:
    the_return = False
    x_overlap = max(0, min(rect1[0] + rect1[2], rect2[0] + rect2[2]) - max(rect1[0], rect2[0]))
    y_overlap = max(0, min(rect1[1] + rect1[3], rect2[1] + rect2[3]) - max(rect1[1], rect2[1]))
    overlap_area = x_overlap * y_overlap
    if overlap_area > 0:
        the_return = True
    return the_return


def save_image_with_directory(image, directory, filename) -> None:
    """ 檢查目錄是否存在，如果不存在則創建它"""
    if not os.path.exists(directory):
        os.makedirs(directory)
    # 將圖像保存到文件
    filepath = os.path.join(directory, filename)
    result = cv2.imwrite(filepath, image)
    # print(result)


def send_line(url, name, message, frame) -> None:
    requests.post(url, json={"name": name, "alarm": message, "department": " 【系統處通訊廠】 ", "frame": frame},
                  verify=False)


class Crane:
    """
    塔吊實作
    :param pt_location: 權重檔位置
    :param video_path: 攝影機rtsp，或影片位置
    :param safety_area: 監控安全區域範圍，格式(x, y, w, h)
    """
    def __init__(self, pt_location: str, video_path: str, safety_area: tuple):
        self.pt_location = pt_location
        self.video_path = video_path
        self.safety_area = safety_area
        self.running_time = time.time()
        self.start_time = datetime.datetime.now()
        self.history_alert = list()
        self.alert_elapsed_time = time.time()
        self.classname = self.__class__.__name__
        self.alert_time = datetime.datetime(2019, 1, 1)
        self._receivedframe = None
        self._isread = None
        self._camerastatus = 0

    def receive_frame(self) -> None:
        cap = cv2.VideoCapture(self.video_path)
        while cap.isOpened():
            success = cap.grab()
            if success:
                self._receivedframe = cap
                self._isread = cap.grab()
            else:
                self._isread = cap.grab()
                self._receivedframe = None

    def detect(self) -> None:
        logger.info(f"連接攝影機，開始辨識")
        frame_receiver = threading.Thread(target=self.receive_frame, daemon=True)
        frame_receiver.start()
        time.sleep(1)
        model = YOLO(self.pt_location)
        message = "塔吊偵測中"
        while True:
            checkinarea = False
            if self._isread:
                success, frame = self._receivedframe.retrieve()

                if success:
                    self._camerastatus = 0
                    new_frame = cv2.resize(frame, (480, 640))
                    # Run YOLOv8 inference on the frame
                    results = model(source=new_frame, stream=True, conf=0.5)
                    # Visualize the results on the frame
                    for result in results:
                        boxes = result.boxes  # Boxes object for bbox outputs
                        annotated_frame = result.plot()
                    cv2.rectangle(annotated_frame, (self.safety_area[0], self.safety_area[1]),
                                  (self.safety_area[0] + self.safety_area[2], self.safety_area[1] + self.safety_area[3]),
                                  (255, 0, 255), 1)
                    for r in boxes:
                        if len(r.xyxy) > 0:
                            for i in r.xyxy:
                                react2 = (int(i[0]), int(i[1]), int(i[2] - i[0]), int(i[3] - i[1]))
                                checkinarea = check_area(self.safety_area, react2)
                        if checkinarea:
                            message = "塔吊進入警戒區"
                            logger.info(f"塔吊進入警戒區")
                            self.history_alert.append(annotated_frame)
                            # 連3個frame塔吊進入警戒區，告警時間大於5秒，存檔並發報
                            if (len(self.history_alert) > 3) and (datetime.datetime.now() - self.alert_time > datetime.timedelta(seconds=15)):
                                self.alert_time = datetime.datetime.now()

                                # Send line Notify
                                logger.info("送出line告警")
                                encoded, buffer = cv2.imencode('.jpg', annotated_frame)
                                jpg_as_text = base64.b64encode(buffer).decode()
                                threads = []
                                send_list = ["郭名祐", "me", "宗明課長"]
                                for i, ppl in enumerate(send_list):
                                    threads.append(threading.Thread(target=send_line, args=(
                                    "https://10.252.0.63:8080/message/", ppl, "塔吊進入警戒區", jpg_as_text,)))
                                    threads[i].start()

                                save_image_with_directory(
                                                            annotated_frame,
                                                            f".\\jpgs\\{self.classname}\\{datetime.datetime.now().strftime('%Y-%m-%d')}\\",
                                                            f"{datetime.datetime.now().strftime('%H%M%S')}.jpg"
                                )
                                self.history_alert = list()
                        else:
                            message = "塔吊偵測中"
                            self.history_alert = list()
                    # 寫中文字在畫面上
                    # if isinstance(frame, numpy.ndarray):
                    img = Image.fromarray(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
                    draw = ImageDraw.Draw(img)
                    font_text = ImageFont.truetype('./msjhbd.ttc', 20, encoding="utf-8")
                    draw.text((20, 20), message, (255, 0, 0), font=font_text)
                    new_show = cv2.cvtColor(numpy.asarray(img), cv2.COLOR_RGB2BGR)
                    # Display the annotated frame
                    cv2.imshow("YOLOv8 Inference", new_show)
                    time.sleep(0.3)
                    # Break the loop if 'q' is pressed
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        pass
            else:
                if self._camerastatus == 0:
                    logger.info(f"監視器連線中")
                self._camerastatus += 1
                if self._camerastatus > 100:
                    self.detect()
                continue
                # self.detect()
                # break
        # Release the video capture object and close the display window
        self._receivedframe.release()
        cv2.destroyAllWindows()


