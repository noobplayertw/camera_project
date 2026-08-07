# 发布者代码 (producer.py)
import pika

class Publisher:
    def __init__(self):
        credentials = pika.PlainCredentials('user', 'password')
        parameters = pika.ConnectionParameters('10.252.0.63',
                                               5672,
                                               '/',
                                               credentials)
        self.connection = pika.BlockingConnection(parameters)
        self.channel = self.connection.channel()
    def __del__(self):
        self.connection.close()
    def add_message(self, queue: str, message: str):
        # channel.queue_declare(queue='dajudanA')
        self.channel.queue_declare(queue=queue)

        self.channel.basic_publish(exchange='',
                              routing_key=queue,
                              body=message)
        print(f" [x] Sent {queue} {message}")