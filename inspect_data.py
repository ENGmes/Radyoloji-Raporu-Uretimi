# inspect_data.py — data/ klasörünün yapısını özetler (görüntüleri tek tek listelemez)
from pathlib import Path

for root in [Path("data/iu_xray"), Path("data/iu_raw")]:
    print(f"\n=== {root} ===")
    if not root.exists():
        print("  KLASÖR YOK")
        continue
    items = sorted(root.iterdir())
    if not items:
        print("  (boş)")
    for p in items:
        if p.is_dir():
            n_files = sum(1 for f in p.rglob("*") if f.is_file())
            print(f"  [klasör] {p.name}/  ({n_files} dosya)")
            for q in sorted(p.iterdir())[:3]:          # içinden ilk 3 örnek
                print(f"      örnek: {q.name}")
        else:
            print(f"  [dosya]  {p.name}  ({p.stat().st_size/1024:.0f} KB)")
