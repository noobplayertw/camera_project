import multiprocessing
import cv2
import pika
from typing import Dict

class RabbitMQWorker:
    """處理單個 RabbitMQ 連接的工作者類"""
    def __init__(self):
        self.credentials = pika.PlainCredentials('user', 'password')
        self.parameters = pika.ConnectionParameters(
            host='10.222.1.101',
            port=5672,
            credentials=self.credentials,
            heartbeat=600,
            blocked_connection_timeout=300
        )
        self.connection = None
        self.channel = None

    def connect(self):
        """建立連接"""
        if not self.connection or self.connection.is_closed:
            self.connection = pika.BlockingConnection(self.parameters)
            self.channel = self.connection.channel()

    def close(self):
        """關閉連接"""
        if self.connection and not self.connection.is_closed:
            self.connection.close()

    def send_message(self, queue: str, message: str):
        """發送消息"""
        try:
            self.connect()
            self.channel.queue_declare(queue=queue)
            self.channel.basic_publish(
                exchange='',
                routing_key=queue,
                body=message
            )
            print(f"Successfully sent message to {queue}: {message}")
        except Exception as e:
            print(f"Error sending message to {queue}: {e}")
            self.close()
            self.connect()  # 重試連接

    def send_frame(self, queue: str, frame):
        """發送影像幀"""
        try:
            self.connect()
            queue_args = {'x-message-ttl': 1000}
            self.channel.queue_declare(queue=queue, arguments=queue_args)
            _, buffer = cv2.imencode('.jpg', frame)
            self.channel.basic_publish(
                exchange='',
                routing_key=queue,
                body=buffer.tobytes()
            )
            print(f"Successfully sent frame to {queue}")
        except Exception as e:
            print(f"Error sending frame to {queue}: {e}")
            self.close()
            self.connect()  # 重試連接

def worker_process(task_queue: multiprocessing.Queue, worker: RabbitMQWorker):
    """工作進程的主函數"""
    try:
        while True:
            task = task_queue.get()
            if task is None:  # 結束信號
                break

            task_type, queue, data = task
            if task_type == 'message':
                worker.send_message(queue, data)
            elif task_type == 'frame':
                worker.send_frame(queue, data)

    except Exception as e:
        print(f"Worker process error: {e}")
    finally:
        worker.close()

class MultiprocessRabbitMQSender:
    def __init__(self, num_workers: int = 3):
        self.task_queue = multiprocessing.Queue()
        self.workers = []

        # 創建工作進程
        for _ in range(num_workers):
            worker = RabbitMQWorker()
            p = multiprocessing.Process(
                target=worker_process,
                args=(self.task_queue, worker)
            )
            p.start()
            self.workers.append(p)

    def process_messages(self, frame, counts: Dict[str, str]):
        """處理所有消息和幀的發送"""
        try:
            # 發送計數消息
            for queue, count in counts.items():
                self.task_queue.put(('message', queue, str(count)))

            # 發送幀
            for queue, count in frame.items():
            # if frame is not None:

                self.task_queue.put(('frame', queue, count))

        except Exception as e:
            print(f"Error queuing messages: {e}")

    def close(self):
        """關閉所有工作進程"""
        try:
            # 發送結束信號給所有工作進程
            for _ in self.workers:
                self.task_queue.put(None)

            # 等待所有進程結束
            for worker in self.workers:
                worker.join()

            # 清理隊列
            while not self.task_queue.empty():
                self.task_queue.get()

        except Exception as e:
            print(f"Error closing sender: {e}")
