import datetime
import time
from loguru import logger
from Camera import Camera
from Person import Person
import threading


class MethodMonitor(threading.Thread):
    def __init__(self, obj, method_name, timeout, stop_event):
        super(MethodMonitor, self).__init__()
        self.obj = obj
        self.method_name = method_name
        self.timeout = timeout
        self.stop_event = stop_event

    def run(self):
        while not self.stop_event.is_set():
            start_time = time.time()
            try:
                method = getattr(self.obj, self.method_name)
                method()
            except Exception as e:
                logger.exception(f"Error in {self.method_name}: {e}")

            elapsed_time = time.time() - start_time
            if elapsed_time > self.timeout:
                self.restart_method()

    def restart_method(self):
        logger.warning(f"Restarting method: {self.method_name}")
        try:
            method = getattr(self.obj, self.method_name)
            method()
        except Exception as e:
            logger.exception(f"Error restarting {self.method_name}: {e}")


if __name__ == "__main__":
    logger.add(f"./logs/log_{datetime.datetime.now().strftime('%y-%m-%d')}.log", rotation="100MB",
               encoding="utf-8", enqueue=True, retention="3 days")
    stop_event = threading.Event()
    monitor = None
    logger.info("程式開始運行")
    try:
        # crane = Crane("best.pt", "rtsp://root:av04735004@10.242.20.248/live1s1.sdp", (50, 50, 100, 300))
        # wheelchair = Person("./weights/yolov8n.pt", "rtsp://root:root@10.242.14.32:554/cam1/h264", "./ini/Person.ini")
        # wheelchair = Person("./weights/yolov8n.pt", "rtsp://admin:admin@10.245.12.118:554/onvif-media/media.amp?streamprofile=Profile1&audio=0", "./ini/Person.ini")
        wheelchair = Person("./weights/yolo11n_best.pt", "rtsp://admin:admin@10.245.12.58/channel1", "./ini/Person_count.ini")
        # camera = Camera(crane)
        camera = Camera(wheelchair)
        monitor = MethodMonitor(camera, "run", 5, stop_event)
        monitor.daemon = True
        monitor.start()
        monitor.join()
    except KeyboardInterrupt:
        logger.info("User closed the program")
    except Exception as e:
        logger.error(f"Unhandled exception: {e}", exc_info=True)
        logger.info("Restarting the program")
    finally:
        if monitor is not None:
            stop_event.set()
            monitor.join() if monitor.is_alive() else None  # Wait for the monitor thread to finish if it's still alive
        logger.info("Program terminated")
