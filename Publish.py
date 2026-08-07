# 发布者代码 (producer.py)
import pika
import cv2


class RabbitMQSender:
    def __init__(self):
        try:
            # 使用具體的 IP 地址而不是 hostname
            credentials = pika.PlainCredentials('user', 'password')
            parameters = pika.ConnectionParameters(
                host='10.222.1.101',  # 使用本地 IP 而不是 'localhost'
                port=5672,  # 明確指定 RabbitMQ 默認端口
                credentials=credentials,
                heartbeat=600,  # 增加心跳超時
                blocked_connection_timeout=300
            )

            self.connection = pika.BlockingConnection(parameters)
            print("Successfully connected to RabbitMQ")

            self.channel = self.connection.channel()

            # # 宣告兩個隊列
            # queue_args = {
            #     'x-message-ttl': 2000  # 隊列中所有消息的默認過期時間
            # }
            # self.channel.queue_declare(queue='frame_queue', arguments=queue_args)
            # self.channel.queue_declare(queue='dajudan')

        except Exception as e:
            print(f"Error connecting to RabbitMQ: {e}")
            raise

    def add_message(self, queue: str, message: str):
        # channel.queue_declare(queue='dajudanA')
        # queue_args = {
        #     'x-message-ttl': 1200000  # 隊列中所有消息的默認過期時間
        # }
        self.channel.queue_declare(queue=queue)
        # self.channel.queue_declare(queue=queue, arguments=queue_args)

        self.channel.basic_publish(exchange='',
                                   routing_key=queue,
                                   body=message)
        print(f" [x] Sent {queue} {message}")

    def send_frame(self, queue, frame):
        """發送影像 frame 到 frame_queue"""
        # 宣告兩個隊列
        queue_args = {
            'x-message-ttl': 1000  # 隊列中所有消息的默認過期時間
        }
        self.channel.queue_declare(queue=queue, arguments=queue_args)
        try:
            _, buffer = cv2.imencode('.jpg', frame)
            self.channel.basic_publish(
                exchange='',
                routing_key=queue,
                body=buffer.tobytes()
            )
        except Exception as e:
            print(f"Error sending frame: {e}")

    def close(self):
        """關閉連接"""
        try:
            if self.connection and not self.connection.is_closed:
                self.connection.close()
                print("RabbitMQ connection closed")
        except Exception as e:
            print(f"Error closing connection: {e}")
