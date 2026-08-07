#!/bin/bash
# =============================================================================
# start_camera.sh
# 啟動 USB Webcam 影像辨識腳本（Jetson Desktop 直接顯示）
# 執行方式：bash start_camera.sh
# =============================================================================

VENV_DIR="$HOME/venv_camera"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEIGHTS="$SCRIPT_DIR/best.pt"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC} $1"; }
success() { echo -e "${GREEN}[OK]${NC}   $1"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $1"; }
error()   { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

echo ""
echo "=============================================="
echo "  Taipei Metro 影像辨識啟動腳本"
echo "  Jetson Orin Desktop 模式"
echo "=============================================="
echo ""

# ── 啟動虛擬環境 ──────────────────────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    error "找不到虛擬環境：$VENV_DIR\n請先執行 bash setup_jetson.sh"
fi
source "$VENV_DIR/bin/activate"
info "虛擬環境：$VENV_DIR"

# ── 確認 DISPLAY（Desktop 模式應已設定）────────────────────────────────────────
if [ -z "$DISPLAY" ]; then
    warn "DISPLAY 變數未設定，嘗試設為 :0"
    export DISPLAY=:0
fi
info "DISPLAY=$DISPLAY"

# ── 自動偵測 webcam 裝置 ──────────────────────────────────────────────────────
info "偵測 USB Webcam 裝置..."
echo ""

# 列出所有 v4l2 裝置（過濾掉 media 控制介面）
DETECTED_DEV=""
for dev in /dev/video0 /dev/video1 /dev/video2 /dev/video3; do
    if [ -e "$dev" ]; then
        # 用 v4l2-ctl 確認此裝置是否支援視訊擷取（非 metadata 裝置）
        CAPS=$(v4l2-ctl -d "$dev" --info 2>/dev/null | grep -i "Video Capture" || true)
        if [ -n "$CAPS" ]; then
            FORMATS=$(v4l2-ctl -d "$dev" --list-formats 2>/dev/null | grep -E "MJPG|YUYV|H264" || true)
            echo "  ✓ $dev → 支援視訊擷取"
            if [ -n "$FORMATS" ]; then
                echo "    格式：$(echo $FORMATS | tr '\n' ' ')"
            fi
            if [ -z "$DETECTED_DEV" ]; then
                DETECTED_DEV="$dev"  # 選第一個有效裝置
            fi
        else
            echo "  ✗ $dev → 非擷取裝置（跳過）"
        fi
    fi
done

echo ""

if [ -z "$DETECTED_DEV" ]; then
    warn "自動偵測失敗，預設使用 /dev/video0"
    DETECTED_DEV="/dev/video0"
fi

# 擷取裝置號碼（例如 /dev/video0 → 0）
DEV_IDX="${DETECTED_DEV//[!0-9]/}"
info "使用裝置：$DETECTED_DEV (index=$DEV_IDX)"

# ── 確認權限 ──────────────────────────────────────────────────────────────────
if ! groups "$USER" | grep -q "\bvideo\b"; then
    warn "使用者不在 video 群組，嘗試 newgrp video..."
    warn "若攝影機無法開啟，請重新登入後再試。"
fi

# ── 確認模型檔案 ──────────────────────────────────────────────────────────────
if [ ! -f "$WEIGHTS" ]; then
    warn "找不到 $WEIGHTS，改用預設 yolov8n.pt（會自動下載）"
    WEIGHTS="yolov8n.pt"
fi
info "模型：$WEIGHTS"

# ── 啟動程式 ──────────────────────────────────────────────────────────────────
echo ""
echo "══════════════════════════════════════════════════"
echo "  按 Q 鍵停止辨識"
echo "══════════════════════════════════════════════════"
echo ""

python3 "$SCRIPT_DIR/Dajudan_2-4_linux.py" \
    --weights "$WEIGHTS" \
    --source "$DEV_IDX" \
    --view-img \
    --classes 0

echo ""
success "程式已結束。"
