import multiprocessing
import time
from datetime import datetime
import pymssql
from typing import Dict, Optional

class MSSQLWorker:
    """處理單個 MS SQL 資料庫連線的工作者類別"""
    def __init__(self, host: str = "10.32.4.171", port: int = 1433,
                 user: str = "bd_ap1", password: str = "1pa_db",
                 database: str = "MRTGateFlow", table: str = "AI_GateFlow",
                 station: str = "國父紀念館"):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.table = table
        self.station = station
        self.conn = None

    def connect(self):
        """建立 MS SQL 資料庫連線"""
        if not self.conn:
            try:
                self.conn = pymssql.connect(
                    server=self.host,
                    port=self.port,
                    user=self.user,
                    password=self.password,
                    database=self.database,
                    charset="UTF8",
                    login_timeout=10
                )
            except Exception as e:
                print(f"[MSSQL Worker] 連線失敗 ({self.host}:{self.port}): {e}")
                self.conn = None

    def close(self):
        """關閉資料庫連線"""
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def insert_record(self, gate_name: str, gate_number: int, station: Optional[str] = None):
        """寫入單條統計紀錄至 AI_GateFlow 資料表"""
        station_name = station if station else self.station
        create_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            self.connect()
            if not self.conn:
                return

            with self.conn.cursor() as cursor:
                sql = f"""
                INSERT INTO {self.table} (CreateTime, Station, GateName, GateNumber)
                VALUES (%s, %s, %s, %d)
                """
                cursor.execute(sql, (create_time, station_name, gate_name, int(gate_number)))
            
            self.conn.commit()
            print(f"[MSSQL Success] 寫入成功: {create_time} | {station_name} | {gate_name} | {gate_number}")

        except Exception as e:
            print(f"[MSSQL Error] 寫入失敗 ({gate_name}): {e}")
            if self.conn:
                try:
                    self.conn.rollback()
                except Exception:
                    pass
                self.close()  # 連線錯誤時關閉連線，下次寫入自動重連


def worker_process(task_queue: multiprocessing.Queue,
                   host: str, port: int, user: str, password: str,
                   database: str, table: str, station: str):
    """工作進程的主函數"""
    worker = MSSQLWorker(host=host, port=port, user=user, password=password,
                         database=database, table=table, station=station)
    try:
        while True:
            task = task_queue.get()
            if task is None:  # 結束信號
                break

            # task: (gate_name, gate_number, optional_station)
            if isinstance(task, tuple) and len(task) >= 2:
                gate_name = task[0]
                gate_number = task[1]
                station_name = task[2] if len(task) > 2 else station
                worker.insert_record(gate_name, gate_number, station_name)

    except Exception as e:
        print(f"[MSSQL Process Error]: {e}")
    finally:
        worker.close()


class MultiprocessMSSQLSender:
    """多進程 MS SQL 發送器，介面與 MultiprocessRabbitMQSender 保持相容"""
    def __init__(self, num_workers: int = 2,
                 database: str = "MRTGateFlow",
                 station: str = "國父紀念館",
                 table: str = "AI_GateFlow",
                 save_interval: float = 1.0):
        """
        :param num_workers: 工作進程數量
        :param database: 資料庫名稱 (請傳入實際 DB 名稱)
        :param station: 預設站別中文字 (如: 國父紀念館)
        :param table: 資料表名稱 (預設: AI_GateFlow)
        :param save_interval: 寫入資料庫的最小時間間隔 (秒)，防止每幀頻繁寫入
        """
        self.host = "10.32.4.171"
        self.port = 1433
        self.user = "bd_ap1"
        self.password = "1pa_db"
        self.database = database
        self.table = table
        self.station = station
        self.save_interval = save_interval
        self.last_save_time = 0.0

        self.task_queue = multiprocessing.Queue()
        self.workers = []

        # 創建工作進程
        for _ in range(num_workers):
            p = multiprocessing.Process(
                target=worker_process,
                args=(self.task_queue, self.host, self.port, self.user,
                      self.password, self.database, self.table, self.station)
            )
            p.daemon = True
            p.start()
            self.workers.append(p)

    def process_messages(self, frame=None, counts: Dict[str, str] = None, force: bool = False):
        """
        處理計數訊息的發送 (介面相容 RabbitMQ 版本的 process_messages)
        :param frame: 影像幀或影像字典 (MSSQL 不存圖片，會自動忽略)
        :param counts: 計數字典，如 {'dajudanR': 5, 'dajudanM': 3}
        :param force: 是否忽略時間間隔強制寫入
        """
        if not counts:
            return

        current_time = time.time()
        # 控制寫入頻率，避免每秒 30 幀重複高頻寫入資料庫
        if not force and (current_time - self.last_save_time < self.save_interval):
            return

        self.last_save_time = current_time

        try:
            for gate_name, count_val in counts.items():
                try:
                    gate_num = int(count_val)
                except (ValueError, TypeError):
                    # 如果 count_val 是數字字串以外的內容，嘗試跳過或轉型
                    continue

                # 將 task 放進 Queue 給 Worker 進程異步寫入
                self.task_queue.put((gate_name, gate_num, self.station))

        except Exception as e:
            print(f"[MSSQL Queue Error]: {e}")

    def close(self):
        """關閉所有工作進程"""
        try:
            for _ in self.workers:
                self.task_queue.put(None)

            for worker in self.workers:
                worker.join(timeout=2.0)

            while not self.task_queue.empty():
                self.task_queue.get()

        except Exception as e:
            print(f"[MSSQL Close Error]: {e}")
