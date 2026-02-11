"""Check CUDA availability."""

import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
else:
    print("Running on CPU only")
    print("\nTo enable GPU acceleration:")
    print("1. Check if you have an NVIDIA GPU: nvidia-smi")
    print("2. Install PyTorch with CUDA:")
    print("   uv pip install torch --index-url https://download.pytorch.org/whl/cu118")
