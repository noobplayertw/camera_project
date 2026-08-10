#!/bin/bash
# =============================================================================
# 啟動 Dajudan_2-7_linux.py 影像辨識程式腳本
# 專案路徑：/home/trtc/Desktop/camera_project
# 參數設定：
#   --source 0 : 使用本機攝影機
#   --device 0 : 使用 GPU 裝置 0
#   --view     : 啟用畫面顯示
#   --mirror   : 啟用鏡像模式
# =============================================================================

# 切換工作目錄至專案資料夾 (確保相對路徑與權重檔讀取正常)
PROJECT_DIR="/home/trtc/Desktop/camera_project"
if [ -d "$PROJECT_DIR" ]; then
    cd "$PROJECT_DIR"
else
    # 若在其他目錄執行，使用目前腳本所在目錄
    cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

# 若存在虛擬環境則自動載入
VENV_DIR="$HOME/venv_camera"
if [ -d "$VENV_DIR" ]; then
    source "$VENV_DIR/bin/activate"
fi

# 設定 GUI 顯示環境變數 (Linux Desktop / X11 視窗顯示所需)
if [ -z "$DISPLAY" ]; then
    export DISPLAY=:0
fi

echo "=============================================="
echo "  啟動 Dajudan 影像辨識與照片下載服務"
echo "  - 工作目錄: $(pwd)"
echo "  - 來源: 本機攝影機 (--source 0)"
echo "  - 裝置: GPU 0 (--device 0)"
echo "  - 模式: 視窗顯示 (--view)"
echo "  - 模式: 鏡像顯示 (--mirror)"
echo "=============================================="
echo ""

# 檢查並自動在背景啟動照片下載伺服器 (server.py + Cloudflare Tunnel)
if ! pgrep -f "server.py" > /dev/null; then
    echo "[INFO] 啟動背景照片下載伺服器 server.py..."
    python3 server.py > server.log 2>&1 &
    SERVER_PID=$!
    trap "kill $SERVER_PID 2>/dev/null" EXIT
    sleep 2
fi

# 執行辨識主程式
python3 "Dajudan_2-7_linux.py" \
    --source 0 \
    --device 0 \
    --view \
    --weight yolo26s.pt \
    --mirror

echo ""
echo "[INFO] 程式已停止執行。"
