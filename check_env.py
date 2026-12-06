# check_env.py — Kurulumun doğru olduğunu ve GPU'nun kullanılabildiğini kontrol eder
import sys
import torch, torchvision, transformers, peft, pandas, numpy, sklearn, PIL

# 1) Sürümleri yazdır: tezde "deney ortamı" tablosuna girecek bilgiler
print("Python       :", sys.version.split()[0])
print("PyTorch      :", torch.__version__)
print("torchvision  :", torchvision.__version__)
print("transformers :", transformers.__version__)
print("peft         :", peft.__version__)
print("pandas       :", pandas.__version__)

# 2) PyTorch GPU'yu görüyor mu?
print("CUDA aktif   :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU          :", torch.cuda.get_device_name(0))
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM         : {vram_gb:.1f} GB")

    # 3) Gerçek bir işlem dene: GPU'da 2048x2048 boyutunda matris çarpımı
    a = torch.randn(2048, 2048, device="cuda")
    b = a @ a
    torch.cuda.synchronize()   # GPU işlemi asenkron çalışır; bitmesini bekle
    print("GPU testi    : BAŞARILI", tuple(b.shape))
else:
    print("UYARI: GPU görünmüyor, PyTorch CPU sürümü kurulmuş olabilir.")