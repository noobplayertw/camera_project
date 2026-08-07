import os
import re
import subprocess
import threading
import time
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI(title="Camera Project Photo Download Server")

# 設定照片儲存資料夾 (專案目錄下的 captured_photos)
BASE_DIR = Path(__file__).resolve().parent
PHOTO_DIR = BASE_DIR / "captured_photos"
PHOTO_DIR.mkdir(parents=True, exist_ok=True)

# 將 captured_photos 資料夾掛載為 /download 靜態檔案路由
app.mount("/download", StaticFiles(directory=str(PHOTO_DIR)), name="download")

# 全域變數儲存當前 Cloudflare Tunnel 的公開 URL
current_tunnel_url = None


def start_cloudflare_tunnel(port=8000):
    """在背景啟動 cloudflared tunnel 並自動解析公開 HTTPS 網址"""
    global current_tunnel_url
    cmd = f"cloudflared tunnel --url http://localhost:{port}"

    print("⌛ [Server] 正在啟動 Cloudflare Tunnel 內網穿透通道...")
    try:
        process = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            # 尋找亮藍色的 trycloudflare.com 網址
            match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if match:
                current_tunnel_url = match.group(0)
                print(f"==================================================")
                print(f"🎉 [Server] Cloudflare Tunnel 建立成功！")
                print(f"🌐 公開下載基底網址: {current_tunnel_url}")
                print(f"==================================================")
                break
    except Exception as e:
        print(f"⚠️ [Server] 啟動 Cloudflare Tunnel 失敗 (請確認是否已安裝 cloudflared): {e}")


@app.on_event("startup")
def startup_event():
    """伺服器啟動時，自動開啟背景 Cloudflare Tunnel"""
    thread = threading.Thread(target=start_cloudflare_tunnel, args=(8000,), daemon=True)
    thread.start()


@app.get("/")
def root():
    return {
        "status": "running",
        "message": "Camera Photo Server is Active",
        "tunnel_url": current_tunnel_url,
    }


@app.get("/get_tunnel_url")
def get_tunnel_url():
    """供主程式 Dajudan 查詢當前的公開下載網址"""
    if current_tunnel_url:
        return {"success": True, "tunnel_url": current_tunnel_url}
    else:
        # 如果 Tunnel 尚未建立完成或未安裝，回傳本機 IP 備用
        return {
            "success": False,
            "tunnel_url": None,
            "fallback_url": "http://localhost:8000",
            "message": "Cloudflare Tunnel 尚未連線或未安裝，請使用本地備份網址",
        }


@app.get("/photos/{filename}")
def download_photo(filename: str):
    """直接下載照片 API (支援瀏覽器提示檔名)"""
    file_path = PHOTO_DIR / filename
    if file_path.exists():
        return FileResponse(path=file_path, filename=filename, media_type="image/jpeg")
    return JSONResponse(status_code=404, content={"error": "檔案不存在"})


if __name__ == "__main__":
    print(f"🚀 啟動 Photo Download Server...")
    print(f"📁 照片儲存目錄: {PHOTO_DIR}")
    uvicorn.run(app, host="0.0.0.0", port=8000)
