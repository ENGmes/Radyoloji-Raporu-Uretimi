# Göğüs Röntgenlerinden Otomatik Radyoloji Raporu Üretimi

Bitirme projesi. Görüntü kodlayıcı + küçük dil modeli ile IU X-Ray veri seti
üzerinde İngilizce radyoloji raporu üretimi ve farklı ince ayar stratejilerinin
karşılaştırılması.

> ⚠️ Araştırma ve eğitim amaçlı bir prototiptir. Üretilen raporlar uzman hekim
> değerlendirmesinin yerine geçmez.

## Kurulum
- Python 3.13, PyTorch (CUDA 12.6)
- `uv venv --python 3.13 .venv` → `uv pip install -r requirements.txt`
- Ortam testi: `python check_env.py`

## Veri
Veri depoya dahil değildir.
- Kaggle: raddar/chest-xrays-indiana-university → `data/iu_raw/`
- (İsteğe bağlı) R2Gen IU X-Ray bölmesi → `data/iu_xray/`
- Veri klasörlerini kontrol etmek için: `python inspect_data.py`

## Klasör yapısı
- `notebooks/` – adım adım analiz ve deney defterleri
- `src/` – tekrar kullanılan Python kodları
- `results/` – metrik tabloları ve grafikler
