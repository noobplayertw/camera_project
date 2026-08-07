from ultralytics import YOLO

# 1. 載入模型
model = YOLO("yolov8n.pt")

# 修正後的寫法（建立成 python 腳本執行最安全）
results = model.predict(source=0, device=0, stream=True, show=True)
for r in results:
    pass # 這樣會以產生器 (Generator) 方式運作，記憶體才不會暴增
