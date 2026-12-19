"""Eğitim döngüsü ve değerlendirme yardımcıları.

E1, E2 ve E2+İ deneylerinin hepsi bu fonksiyonları kullanır; deneyler arasında sadece
modelin hangi kısmının eğitildiği ve ipucunun verilip verilmediği değişir.

Terimler:
    epoch           : eğitim setinin tamamının bir kez dolaşılması
    batch           : modele aynı anda verilen örnek grubu
    gradyan biriktirme (accumulation): birkaç küçük batch'in gradyanını toplayıp tek adım atmak.
                      Bellek küçük batch kadar harcanır, ama adım büyük batch'teki gibi olur.
    warmup + cosine : öğrenme oranı önce 0'dan yavaşça yükselir (warmup), sonra kosinüs
                      eğrisiyle yavaş yavaş 0'a iner.
    erken durdurma  : val kaybı 'patience' epoch boyunca iyileşmezse eğitimi kes.
"""
import math
import time

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------- öğrenme oranı planı
def warmup_cosine(opt, warmup_steps, total_steps):
    """lr çarpanı: 0 -> 1 (warmup boyunca doğrusal), sonra 1 -> 0 (kosinüs eğrisi)."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


# ---------------------------------------------------------------- veri
def batches(idx, bs, shuffle=False, rng=None):
    """Satır indekslerini bs'lik gruplara böler (istenirse önce karıştırır)."""
    idx = np.asarray(idx)
    if shuffle:
        idx = rng.permutation(idx)
    for s in range(0, len(idx), bs):
        yield idx[s:s + bs]


def make_batch(grid, df, b, use_hints=False):
    """Bir batch için görüntü özellikleri, hedef raporlar ve (istenirse) ipuçları."""
    g = torch.from_numpy(grid[b].astype(np.float32))          # float16 -> float32
    reports = df["report_clean"].iloc[b].tolist()
    hints = df["hint"].iloc[b].tolist() if use_hints else None
    return g, reports, hints


# ---------------------------------------------------------------- ağırlık kaydetme
def trainable_state(model):
    """Sadece EĞİTİLEN parametreler (E1'de projeksiyon + görünüm vektörü, ~8 MB).

    Donuk dil modelini (~1 GB) her seferinde kaydetmeye gerek yok: Hugging Face'ten
    her zaman aynı hâliyle yeniden yüklenebilir.
    """
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def load_trainable(model, state):
    """trainable_state ile kaydedilen ağırlıkları modele geri yükler."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"Beklenmeyen anahtarlar: {unexpected[:5]}"


# ---------------------------------------------------------------- değerlendirme
@torch.no_grad()
def eval_loss(model, grid, df, idx, bs=16, use_hints=False):
    """Bir bölmede (ör. val) ortalama kayıp. Gradyan hesaplanmaz, ağırlıklar değişmez."""
    model.eval()
    total, n = 0.0, 0
    for b in batches(idx, bs):
        g, r, h = make_batch(grid, df, b, use_hints)
        total += model(g, r, hints=h).item() * len(b)
        n += len(b)
    return total / n


@torch.no_grad()
def generate_reports(model, grid, df, idx, bs=16, use_hints=False, verbose=True, **gen_kwargs):
    """Verilen satırlar için rapor üretir. gen_kwargs -> model.generate (num_beams, ...)."""
    model.eval()
    out, t0 = [], time.time()
    blist = list(batches(idx, bs))
    for i, b in enumerate(blist, 1):
        g, _, h = make_batch(grid, df, b, use_hints)
        out += model.generate(g, hints=h, **gen_kwargs)
        if verbose and (i % 10 == 0 or i == len(blist)):
            print(f"  üretim {i}/{len(blist)} batch | {time.time() - t0:5.0f} sn")
    return out


# ---------------------------------------------------------------- eğitim
def train(model, grid, df, train_idx, val_idx, *, epochs=8, bs=8, accum=2, lr=3e-4,
          warmup_steps=100, weight_decay=0.01, max_grad_norm=1.0, patience=2,
          use_hints=False, ckpt_path=None, seed=42, log_every=50):
    """Eğitilebilir parametreleri eğitir; her epoch sonunda val kaybını ölçer.

    En iyi val kaybına sahip epoch'un ağırlıkları ckpt_path'e kaydedilir ve eğitim
    bitince modele geri yüklenir. Her epoch'un kayıtlarını bir DataFrame olarak döndürür.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    batches_per_epoch = math.ceil(len(train_idx) / bs)
    steps_per_epoch = math.ceil(batches_per_epoch / accum)      # optimizer adımı sayısı
    sched = warmup_cosine(opt, warmup_steps, steps_per_epoch * epochs)
    print(f"{len(train_idx)} örnek | batch {bs} x biriktirme {accum} = etkin batch {bs * accum} | "
          f"epoch başına {steps_per_epoch} adım | en fazla {epochs} epoch")

    history, best, bad, best_state = [], float("inf"), 0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()                       # gradient checkpointing sadece train modunda çalışır
        opt.zero_grad(set_to_none=True)
        run, nb, t_ep = 0.0, 0, time.time()
        for i, b in enumerate(batches(train_idx, bs, shuffle=True, rng=rng), 1):
            g, r, h = make_batch(grid, df, b, use_hints)
            loss = model(g, r, hints=h)
            (loss / accum).backward()       # gradyanlar toplanır, henüz adım yok
            run += loss.item()
            nb += 1
            if i % accum == 0 or i == batches_per_epoch:
                torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if i % log_every == 0:
                sec = time.time() - t_ep
                eta = sec / i * (batches_per_epoch - i)
                print(f"  epoch {ep} | batch {i:4d}/{batches_per_epoch} | eğitim kaybı (son ort.) "
                      f"{run / nb:.4f} | lr {sched.get_last_lr()[0]:.2e} | epoch bitimine ~{eta / 60:.1f} dk")

        train_loss = run / nb
        val_loss = eval_loss(model, grid, df, val_idx, use_hints=use_hints)
        minutes = (time.time() - t0) / 60
        improved = val_loss < best - 1e-4
        history.append(dict(epoch=ep, train_loss=train_loss, val_loss=val_loss, minutes=minutes))
        print(f"EPOCH {ep}: eğitim {train_loss:.4f} | val {val_loss:.4f} | {minutes:.1f} dk"
              + ("  <- en iyi, kaydedildi" if improved else ""))

        if improved:
            best, bad, best_state = val_loss, 0, trainable_state(model)
            if ckpt_path is not None:
                torch.save(best_state, ckpt_path)
        else:
            bad += 1
            if bad >= patience:
                print(f"Val kaybı {patience} epoch boyunca iyileşmedi -> erken durdurma.")
                break

    load_trainable(model, best_state)
    print(f"En iyi val kaybı {best:.4f}; o epoch'un ağırlıkları modele yüklendi.")
    return pd.DataFrame(history)
