#!/bin/bash
# =============================================================================
# diagnose_cuda.sh
# Run this on Jetson to diagnose why CUDA is unavailable
# Usage: bash diagnose_cuda.sh
# =============================================================================

echo ""
echo "=============================================="
echo "  Jetson CUDA Diagnosis Tool"
echo "=============================================="
echo ""

# ── 1. JetPack / OS Info ──────────────────────────────────────────────────────
echo "[1/7] System Info:"
echo "  OS       : $(lsb_release -ds 2>/dev/null || cat /etc/os-release | grep PRETTY_NAME | cut -d= -f2)"
echo "  Kernel   : $(uname -r)"
echo "  Machine  : $(uname -m)"
# JetPack version
if [ -f /etc/nv_tegra_release ]; then
    echo "  JetPack  : $(cat /etc/nv_tegra_release | head -1)"
elif [ -f /etc/nv_build_sys_type ]; then
    cat /etc/nv_build_sys_type
fi
echo ""

# ── 2. NVIDIA GPU ─────────────────────────────────────────────────────────────
echo "[2/7] NVIDIA GPU:"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null \
        | awk '{print "  GPU      : " $0}' \
        || echo "  nvidia-smi found but failed to query"
else
    echo "  [WARN] nvidia-smi not found"
fi

# tegrastats (Jetson-specific)
if command -v tegrastats &>/dev/null; then
    echo "  tegrastats: available (Jetson GPU confirmed)"
else
    echo "  [WARN] tegrastats not found"
fi
echo ""

# ── 3. CUDA Installation ──────────────────────────────────────────────────────
echo "[3/7] CUDA Installation:"
if [ -d /usr/local/cuda ]; then
    CUDA_VER=$(cat /usr/local/cuda/version.txt 2>/dev/null || nvcc --version 2>/dev/null | grep release | awk '{print $6}' | tr -d ',')
    echo "  CUDA dir : /usr/local/cuda -> $(readlink /usr/local/cuda 2>/dev/null || echo '(no symlink)')"
    echo "  CUDA ver : $CUDA_VER"
else
    echo "  [WARN] /usr/local/cuda not found"
fi

if command -v nvcc &>/dev/null; then
    echo "  nvcc     : $(nvcc --version | grep release)"
else
    echo "  [WARN] nvcc not in PATH"
    echo "         Try: export PATH=/usr/local/cuda/bin:\$PATH"
fi
echo ""

# ── 4. PyTorch (System-level) ─────────────────────────────────────────────────
echo "[4/7] System-level PyTorch (outside venv):"
/usr/bin/python3 -c "
import torch
print(f'  Version  : {torch.__version__}')
print(f'  CUDA     : {torch.cuda.is_available()}')
print(f'  Location : {torch.__file__}')
" 2>/dev/null || echo "  [WARN] No system-level torch found"
echo ""

# ── 5. PyTorch in venv ────────────────────────────────────────────────────────
VENV_DIR="$HOME/venv_camera"
echo "[5/7] PyTorch inside venv ($VENV_DIR):"
if [ -f "$VENV_DIR/bin/python3" ]; then
    "$VENV_DIR/bin/python3" -c "
import torch
print(f'  Version  : {torch.__version__}')
print(f'  CUDA     : {torch.cuda.is_available()}')
print(f'  Location : {torch.__file__}')
if torch.cuda.is_available():
    print(f'  GPU Name : {torch.cuda.get_device_name(0)}')
else:
    print(f'  cu ver   : {torch.version.cuda}')
" 2>/dev/null || echo "  [WARN] torch not found in venv"
else
    echo "  [WARN] venv not found at $VENV_DIR"
fi
echo ""

# ── 6. LD_LIBRARY_PATH / CUDA libs ───────────────────────────────────────────
echo "[6/7] CUDA Library Path:"
echo "  LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-'(not set)'}"
# Check if libcuda.so exists
for search_path in /usr/lib/aarch64-linux-gnu /usr/local/cuda/lib64 /usr/lib; do
    if ls "$search_path"/libcuda.so* 2>/dev/null | head -1 | grep -q libcuda; then
        echo "  libcuda.so found in: $search_path"
    fi
done
echo ""

# ── 7. Python / pip versions ─────────────────────────────────────────────────
echo "[7/7] Python Environment:"
echo "  System python3 : $(python3 --version 2>&1)"
if [ -f "$VENV_DIR/bin/python3" ]; then
    echo "  venv   python3 : $("$VENV_DIR/bin/python3" --version 2>&1)"
fi
echo ""

echo "=============================================="
echo "  Diagnosis complete."
echo "  Share the output above to identify the issue."
echo "=============================================="
echo ""
