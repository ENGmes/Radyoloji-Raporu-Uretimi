"""IU X-Ray veri yükleme: R2Gen bölmesi + Kaggle ham verisi tek tabloda."""
import json
from pathlib import Path

import pandas as pd

from .text_clean import clean_report_iu


def load_iu(data_dir="../data") -> pd.DataFrame:
    """R2Gen annotation.json ile Kaggle indiana_reports.csv'yi birleştirir.

    Dönen tablo, her satır bir çalışma (study):
      id, uid, split            -> R2Gen kimliği, Kaggle kimliği, train/val/test
      image_paths               -> [frontal, lateral] tam dosya yolları
      report                    -> R2Gen'deki rapor (= Kaggle 'findings')
      report_clean              -> R2Gen tarzı temizlenmiş rapor (MODELİN HEDEFİ)
      impression, MeSH, Problems-> Kaggle'dan ek bilgiler
      is_normal                 -> MeSH yalnızca 'normal' mi
    """
    data_dir = Path(data_dir)
    ann = json.load(open(data_dir / "iu_xray" / "annotation.json", encoding="utf-8"))

    rows = [item for split in ann for item in ann[split]]
    df = pd.DataFrame(rows)
    # 'CXR2384_IM-0942' -> 2384  (Kaggle'daki uid)
    df["uid"] = df["id"].str.extract(r"CXR(\d+)_", expand=False).astype(int)
    df["image_paths"] = df["image_path"].apply(
        lambda ps: [str(data_dir / "iu_xray" / "images" / p) for p in ps]
    )

    raw = pd.read_csv(data_dir / "iu_raw" / "indiana_reports.csv")
    df = df.merge(raw[["uid", "impression", "MeSH", "Problems"]], on="uid", how="left")

    df["report_clean"] = df["report"].apply(clean_report_iu)
    df["is_normal"] = df["MeSH"].str.strip().str.lower() == "normal"
    return df[["id", "uid", "split", "image_paths", "report", "report_clean",
               "impression", "MeSH", "Problems", "is_normal"]]
