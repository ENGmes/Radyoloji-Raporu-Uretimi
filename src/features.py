"""Görüntü özellik çıkarma (embedding): önceden eğitilmiş, DONDURULMUŞ bir CNN ile.

Her görüntü için iki tür özellik kaydedilir:
  pooled : [1024]      -> görüntünün tek vektörlük özeti (B2 ve sınıflandırıcı için)
  grid   : [49, 1024]  -> 7x7 bölgenin her biri için ayrı vektör (dil modeli için)

Özellikler bir kez çıkarılıp diske kaydedilir; eğitimde CNN tekrar çalıştırılmaz.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ImageNet ile eğitilmiş modeller, girdinin ImageNet istatistikleriyle normalize edilmesini bekler
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),          # tüm görüntüler aynı boyuta
    transforms.ToTensor(),                  # PIL -> [3, 224, 224] tensör, değerler 0..1
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class ImageListDataset(Dataset):
    """Bir dosya yolu listesini sırayla yükleyen basit Dataset."""

    def __init__(self, paths, transform=eval_transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img)


def build_densenet121():
    """ImageNet ağırlıklı DenseNet-121'in yalnızca 'özellik' kısmı (sınıflandırma katmanı yok)."""
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    encoder = model.features      # son katman: [B, 1024, 7, 7]
    encoder.eval()                # BatchNorm/Dropout -> değerlendirme modu
    for p in encoder.parameters():
        p.requires_grad = False   # ağırlıkları DONDUR (eğitmiyoruz)
    return encoder


@torch.no_grad()                  # gradyan hesaplama yok -> daha az bellek, daha hızlı
def encode_batch(encoder, x):
    """[B,3,224,224] -> pooled [B,1024], grid [B,49,1024]"""
    fmap = F.relu(encoder(x))                                   # [B,1024,7,7]
    pooled = F.adaptive_avg_pool2d(fmap, 1).flatten(1)          # [B,1024]
    grid = fmap.flatten(2).transpose(1, 2)                      # [B,49,1024]
    return pooled, grid


def extract_features(df, out_path, batch_size=32, device=None):
    """df'deki her çalışmanın 2 görüntüsünü kodlayıp .npz dosyasına kaydeder.

    Kaydedilen diziler:
      ids    : [N]               çalışma kimlikleri (df['id'] sırasıyla)
      pooled : [N, 2, 1024]      (0 = frontal, 1 = lateral)
      grid   : [N, 2, 49, 1024]  float16 (disk ve bellekten tasarruf)
    """
    from tqdm.auto import tqdm

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder = build_densenet121().to(device)

    # Her çalışmada tam 2 görüntü var -> düz bir listeye aç: [s0_v0, s0_v1, s1_v0, ...]
    paths = [p for ps in df["image_paths"] for p in ps]
    assert len(paths) == 2 * len(df), "Her çalışmada 2 görüntü bekleniyordu"

    loader = DataLoader(ImageListDataset(paths), batch_size=batch_size,
                        shuffle=False, num_workers=0)   # Windows+notebook için 0 en güvenlisi

    pooled_all, grid_all = [], []
    for x in tqdm(loader, desc="Özellik çıkarma"):
        x = x.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            pooled, grid = encode_batch(encoder, x)
        pooled_all.append(pooled.float().cpu())
        grid_all.append(grid.half().cpu())

    n = len(df)
    pooled = torch.cat(pooled_all).reshape(n, 2, 1024).numpy()
    grid = torch.cat(grid_all).reshape(n, 2, 49, 1024).numpy()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, ids=df["id"].to_numpy(), pooled=pooled, grid=grid)
    return out_path
