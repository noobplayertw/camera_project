#!/bin/bash
# =============================================================================
# setup_jetson.sh
# Jetson Orin (JetPack 6.2.1 / Ubuntu 22.04) 一鍵環境安裝腳本
# 執行方式：bash setup_jetson.sh
# =============================================================================

set -e  # 任何錯誤立即停止

# ── 顏色輸出 ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC} $1"; }
success() { echo -e "${GREEN}[OK]${NC}   $1"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $1"; }
error()   { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

VENV_DIR="$HOME/venv_camera"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ""
echo "=============================================="
echo "  Jetson Orin 影像辨識環境安裝腳本"
echo "  JetPack 6.2.1 / Ubuntu 22.04"
echo "=============================================="
echo ""

# ── Step 1：系統套件 ──────────────────────────────────────────────────────────
info "Step 1/5：安裝系統依賴套件..."
sudo apt-get update -qq
sudo apt-get install -y \
    python3-pip \
    python3-venv \
    python3-dev \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    v4l-utils \
    libv4l-dev \
    ffmpeg \
    --no-install-recommends
success "系統套件安裝完成"

# ── Step 2：Webcam 權限 ───────────────────────────────────────────────────────
info "Step 2/5：設定 Webcam 裝置權限..."
# 將目前使用者加入 video 群組
if ! groups "$USER" | grep -q "\bvideo\b"; then
    sudo usermod -aG video "$USER"
    warn "已將 $USER 加入 video 群組，重新登入後生效。"
    warn "本次安裝繼續，但啟動攝影機前請重新登入或執行: newgrp video"
else
    success "使用者 $USER 已在 video 群組"
fi

# 列出所有 video 裝置
info "偵測到以下 Video 裝置："
v4l2-ctl --list-devices 2>/dev/null || warn "v4l2-ctl 無法取得裝置清單，繼續..."

# ── Step 3：建立虛擬環境 ──────────────────────────────────────────────────────
info "Step 3/5：建立 Python 虛擬環境 ($VENV_DIR)..."
info "使用 --system-site-packages 以繼承 JetPack 的 PyTorch/CUDA 環境"

if [ -d "$VENV_DIR" ]; then
    warn "虛擬環境已存在，跳過建立步驟"
else
    python3 -m venv "$VENV_DIR" --system-site-packages
    success "虛擬環境建立完成"
fi

# ── Step 4：啟動 venv 並安裝套件 ─────────────────────────────────────────────
info "Step 4/5：安裝 Python 套件..."
source "$VENV_DIR/bin/activate"

# 確認 torch 是否可用（應繼承自系統）
python3 -c "import torch; print(f'  PyTorch 版本：{torch.__version__}，CUDA 可用：{torch.cuda.is_available()}')" \
    || warn "PyTorch 未找到，請確認 JetPack 已正確安裝"

# 升級 pip
pip install --upgrade pip -q

# 安裝專案需求套件
if [ -f "$SCRIPT_DIR/requirements_jetson.txt" ]; then
    pip install -r "$SCRIPT_DIR/requirements_jetson.txt"
    success "Python 套件安裝完成"
else
    warn "找不到 requirements_jetson.txt，手動安裝核心套件..."
    pip install ultralytics shapely numpy Pillow PyYAML requests tqdm psutil
fi

# ── Step 5：驗證環境 ──────────────────────────────────────────────────────────
info "Step 5/5：驗證安裝結果..."
echo ""
python3 -c "
import sys
results = []

# OpenCV
try:
    import cv2
    results.append(('OpenCV',       cv2.__version__,       'OK'))
except ImportError as e:
    results.append(('OpenCV',       str(e),                'FAIL'))

# PyTorch
try:
    import torch
    cuda = torch.cuda.is_available()
    results.append(('PyTorch',      torch.__version__,     'OK'))
    results.append(('CUDA 可用',    str(cuda),             'OK' if cuda else 'WARN'))
except ImportError as e:
    results.append(('PyTorch',      str(e),                'FAIL'))

# Ultralytics
try:
    import ultralytics
    results.append(('Ultralytics',  ultralytics.__version__, 'OK'))
except ImportError as e:
    results.append(('Ultralytics',  str(e),                'FAIL'))

# Shapely
try:
    import shapely
    results.append(('Shapely',      shapely.__version__,   'OK'))
except ImportError as e:
    results.append(('Shapely',      str(e),                'FAIL'))

# NumPy
try:
    import numpy as np
    results.append(('NumPy',        np.__version__,        'OK'))
except ImportError as e:
    results.append(('NumPy',        str(e),                'FAIL'))

print('  {:<15} {:<25} {}'.format('套件', '版本', '狀態'))
print('  ' + '-' * 55)
for name, ver, status in results:
    mark = '✓' if status == 'OK' else ('⚠' if status == 'WARN' else '✗')
    print(f'  {mark} {name:<14} {ver:<25} {status}')
"
echo ""

success "安裝完成！"
echo ""
echo "══════════════════════════════════════════════════"
echo "  啟動方式："
echo "  cd $(dirname $SCRIPT_DIR)/Camera"
echo "  source $VENV_DIR/bin/activate"
echo "  bash start_camera.sh"
echo "══════════════════════════════════════════════════"
echo ""
