#!/bin/bash
# =============================================================================
# fix_cuda_torch.sh
# Fix "CUDA not available" on Jetson Orin (JetPack 6.x)
#
# Root Cause:
#   pip 預設安裝的 torch 是 CPU-only 版本。
#   Jetson 必須使用 NVIDIA Jetson AI Lab 提供的 CUDA 版 wheel。
#
# Usage: bash fix_cuda_torch.sh
# =============================================================================

set -e
VENV_DIR="$HOME/venv_camera"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC} $1"; }
success() { echo -e "${GREEN}[OK]${NC}   $1"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $1"; }
error()   { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

echo ""
echo "=============================================="
echo "  Fix CUDA for PyTorch on Jetson Orin"
echo "  JetPack 6.x / CUDA 12.6"
echo "=============================================="
echo ""

# ── 啟動 venv ─────────────────────────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    error "venv not found at $VENV_DIR. Run setup_jetson.sh first."
fi
source "$VENV_DIR/bin/activate"
info "Activated venv: $VENV_DIR"

# ── Step 1: 移除舊的 CPU-only torch ──────────────────────────────────────────
info "Step 1: Removing CPU-only torch (if any)..."
pip uninstall torch torchvision torchaudio -y 2>/dev/null || true
success "Old torch removed (or was not installed)"

# ── Step 2: 設定 CUDA 環境變數 ────────────────────────────────────────────────
info "Step 2: Setting CUDA environment..."
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

CUDA_VER=$(nvcc --version 2>/dev/null | grep release | awk '{print $6}' | tr -d ',' || echo "unknown")
info "CUDA version detected: $CUDA_VER"

# ── Step 3: 安裝 JetPack CUDA-enabled PyTorch ────────────────────────────────
# NVIDIA Jetson AI Lab 官方 pip index for JetPack 6.x (CUDA 12.6)
JETSON_PYPI="https://pypi.jetson-ai-lab.dev/jp6/cu126"

info "Step 3: Installing PyTorch from NVIDIA Jetson AI Lab..."
info "Source: $JETSON_PYPI"
echo ""

pip install torch torchvision torchaudio \
    --index-url "$JETSON_PYPI" \
    --trusted-host pypi.jetson-ai-lab.dev

echo ""
success "PyTorch installed from Jetson AI Lab"

# ── Step 4: 驗證 CUDA ─────────────────────────────────────────────────────────
info "Step 4: Verifying CUDA availability..."
echo ""

python3 -c "
import torch
print(f'  PyTorch version : {torch.__version__}')
print(f'  CUDA available  : {torch.cuda.is_available()}')
print(f'  CUDA version    : {torch.version.cuda}')

if torch.cuda.is_available():
    print(f'  GPU name        : {torch.cuda.get_device_name(0)}')
    # Quick tensor test on GPU
    x = torch.tensor([1.0, 2.0]).cuda()
    print(f'  GPU tensor test : {x} => PASS')
else:
    print('')
    print('  [WARN] CUDA still not available after installation.')
    print('  Possible causes:')
    print('  1. JetPack PyTorch wheel version mismatch')
    print('  2. LD_LIBRARY_PATH missing CUDA libs')
    print('  3. Run: bash diagnose_cuda.sh for details')
"

echo ""

# ── Step 5: 加入 CUDA 環境變數到 venv activate ────────────────────────────────
info "Step 5: Adding CUDA paths to venv activate script..."
ACTIVATE_SCRIPT="$VENV_DIR/bin/activate"

# 避免重複寫入
if ! grep -q "CUDA paths for Jetson" "$ACTIVATE_SCRIPT"; then
    cat >> "$ACTIVATE_SCRIPT" << 'EOF'

# CUDA paths for Jetson (added by fix_cuda_torch.sh)
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
EOF
    success "CUDA paths added to $ACTIVATE_SCRIPT"
else
    info "CUDA paths already in activate script, skipping."
fi

echo ""
echo "=============================================="
echo "  Done! Next: restart the terminal and run:"
echo "    source ~/venv_camera/bin/activate"
echo "    python3 -c \"import torch; print(torch.cuda.is_available())\""
echo "=============================================="
echo ""
