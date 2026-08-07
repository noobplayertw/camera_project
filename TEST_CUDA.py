import torch
import torchvision

print("PyTorch 版本:", torch.__version__)
print("Torchvision 版本:", torchvision.__version__)
print("CUDA 是否可用:", torch.cuda.is_available())
