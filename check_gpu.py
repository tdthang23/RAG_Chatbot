
import torch

print("=" * 55)
print("       KIỂM TRA GPU - PYTORCH - CUDA")
print("=" * 55)

print(f"PyTorch version : {torch.__version__}")
print(f"PyTorch CUDA    : {torch.version.cuda}")
print(f"CUDA available  : {torch.cuda.is_available()}")

if torch.cuda.is_available():
    device = torch.device("cuda:0")

    print(f"GPU name        : {torch.cuda.get_device_name(0)}")
    print(f"Compute cap.    : {torch.cuda.get_device_capability(0)}")

    props = torch.cuda.get_device_properties(0)
    print(f"VRAM total      : {props.total_memory / 1024**3:.2f} GB")

    # Chạy một phép tính thực tế trên GPU
    try:
        a = torch.randn(2048, 2048, device=device)
        b = torch.randn(2048, 2048, device=device)
        c = a @ b
        torch.cuda.synchronize()

        print("\n[PASS] PyTorch tính toán được trên GPU!")
        print(f"Result shape    : {tuple(c.shape)}")
        print(f"VRAM allocated  : {torch.cuda.memory_allocated() / 1024**2:.1f} MB")

        del a, b, c

    except Exception as e:
        print(f"\n[FAIL] CUDA có nhưng chạy tính toán bị lỗi: {e}")
else:
    print("\n[FAIL] PyTorch chưa sử dụng được CUDA.")
    print("Kiểm tra bản PyTorch và driver NVIDIA.")

print("=" * 55)
