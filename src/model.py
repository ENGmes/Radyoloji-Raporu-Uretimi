"""Rapor üretim modeli: görüntü özellikleri -> projeksiyon -> dil modeli.

Akış (bir çalışma için):
    grid [2, 49, 1024]  --Projector-->  98 "görsel token" [98, H]
    + ipucu/istem metni ("Possible findings: ... Findings:")
    + hedef rapor (sadece eğitimde)
    -> dil modeli (Qwen2.5-0.5B vb.) -> sonraki kelimeyi tahmin et

Kayıp (loss) SADECE rapor tokenlarında hesaplanır; görsel tokenlar ve istem için
etiket -100'dür (PyTorch'ta "bunu yok say" anlamına gelir).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class Projector(nn.Module):
    """'Tercüman': 1024 boyutlu görüntü vektörünü dil modelinin kelime vektörü boyutuna çevirir."""

    def __init__(self, in_dim, out_dim, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


class ReportGenerator(nn.Module):
    def __init__(self, llm_name="Qwen/Qwen2.5-0.5B", feat_dim=1024, dtype=torch.bfloat16,
                 gradient_checkpointing=False):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(llm_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # transformers 5.x: 'dtype' (eski sürümlerde 'torch_dtype').
        # use_kernels=False: 'kernels' paketi kuruluysa transformers hızlandırıcı çekirdekler yüklemeye
        # çalışıyor; bunlar Windows'ta olmayan 'triton'a ihtiyaç duyuyor. Kapatıyoruz.
        self.llm = AutoModelForCausalLM.from_pretrained(llm_name, dtype=dtype, use_kernels=False)
        for p in self.llm.parameters():          # yazar (dil modeli) DONUK
            p.requires_grad = False
        if gradient_checkpointing:
            # Ara sonuçları saklamak yerine geri yayılımda yeniden hesapla: daha az bellek, biraz daha yavaş
            # transformers 5.x'teki yeni adı; eskisi (gradient_checkpointing_enable) uyarı veriyor
            self.llm.activation_checkpointing_enable()
            self.llm.config.use_cache = False   # checkpointing ile önbellek birlikte çalışmıyor
        hid = self.llm.config.hidden_size
        self.proj = Projector(feat_dim, hid)      # eğitilen kısım
        # frontal / lateral görüntüyü ayırt etmek için öğrenilen iki küçük vektör
        self.view_emb = nn.Parameter(torch.zeros(2, hid))

    # ---------- yardımcılar ----------
    @property
    def device(self):
        return self.view_emb.device

    def trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _embed(self, ids):
        return self.llm.get_input_embeddings()(ids)

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0].to(self.device)

    @staticmethod
    def prompt_text(hint=None):
        return f"{hint} Findings:" if hint else "Findings:"

    def encode_images(self, grid):
        """grid [B, 2, 49, D] -> görsel tokenlar [B, 98, H] (dil modelinin veri tipinde)."""
        B = grid.shape[0]
        v = self.proj(grid.to(self.device).float())            # [B, 2, 49, H]
        v = v + self.view_emb[None, :, None, :]                # görünüm bilgisi ekle
        return v.reshape(B, -1, v.shape[-1]).to(self.llm.dtype)

    # ---------- eğitim ----------
    def forward(self, grid, reports, hints=None, max_report_tokens=128):
        vis = self.encode_images(grid)
        B, n_vis, H = vis.shape
        embs, labels = [], []
        for i in range(B):
            p_ids = self._ids(self.prompt_text(hints[i] if hints else None))
            r_ids = self._ids(" " + reports[i])[:max_report_tokens]
            r_ids = torch.cat([r_ids, torch.tensor([self.tok.eos_token_id], device=self.device)])
            embs.append(torch.cat([vis[i], self._embed(p_ids), self._embed(r_ids)]))
            ignore = torch.full((n_vis + len(p_ids),), -100, device=self.device)
            labels.append(torch.cat([ignore, r_ids]))

        # Sağdan doldurma (padding): kısa örneklerin sonu boş kalır, maske 0 olur
        L = max(e.shape[0] for e in embs)
        E = torch.zeros(B, L, H, dtype=vis.dtype, device=self.device)
        LAB = torch.full((B, L), -100, dtype=torch.long, device=self.device)
        M = torch.zeros(B, L, dtype=torch.long, device=self.device)
        for i, (e, l) in enumerate(zip(embs, labels)):
            n = e.shape[0]
            E[i, :n], LAB[i, :n], M[i, :n] = e, l, 1

        # BELLEK TASARRUFU: dil modelinin son katmanı (lm_head) her konum için ~152.000 kelimelik bir
        # olasılık vektörü üretir. Bunu 160+ konumun hepsi için yapmak çok bellek ister. Biz sadece
        # rapor tokenlarını tahmin eden konumlarda hesaplıyoruz.
        hidden = self.llm.model(inputs_embeds=E, attention_mask=M).last_hidden_state   # [B, L, H]
        # t konumundaki gizli durum, t+1'deki tokenı tahmin eder ("bir sağa kaydırma")
        target = LAB[:, 1:]
        keep = target != -100
        logits = self.llm.lm_head(hidden[:, :-1][keep]).float()                       # [K, V]
        return F.cross_entropy(logits, target[keep])

    # ---------- üretim ----------
    @torch.no_grad()
    def generate(self, grid, hints=None, max_new_tokens=128, num_beams=1, repetition_penalty=1.0,
                 **gen_kwargs):
        """gen_kwargs: Hugging Face generate'e aynen iletilir (ör. no_repeat_ngram_size=3:
        aynı 3 kelimelik dizi bir raporda ikinci kez yazılamaz -> tekrar döngüsünü kırar)."""
        vis = self.encode_images(grid)
        B, _, H = vis.shape
        prefixes = [torch.cat([vis[i], self._embed(self._ids(self.prompt_text(hints[i] if hints else None)))])
                    for i in range(B)]
        # Üretimde SOLDAN doldurma: her örneğin son tokenı aynı hizada olmalı
        L = max(p.shape[0] for p in prefixes)
        E = torch.zeros(B, L, H, dtype=vis.dtype, device=self.device)
        M = torch.zeros(B, L, dtype=torch.long, device=self.device)
        for i, p in enumerate(prefixes):
            n = p.shape[0]
            E[i, L - n:], M[i, L - n:] = p, 1
        out = self.llm.generate(inputs_embeds=E, attention_mask=M, max_new_tokens=max_new_tokens,
                                do_sample=False, num_beams=num_beams, use_cache=True,
                                repetition_penalty=repetition_penalty,
                                eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id,
                                **gen_kwargs)
        return [t.strip() for t in self.tok.batch_decode(out, skip_special_tokens=True)]
