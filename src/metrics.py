"""Metin benzerliği metrikleri (NLG): BLEU-1..4, METEOR, ROUGE-L, CIDEr.

Literatürle (R2Gen, R2GenGPT) aynı uygulamayı kullanmak için pycocoevalcap paketi
kullanılır. METEOR Java gerektirir ve Windows'ta takılabildiği için varsayılan olarak
KAPALIDIR; Linux ortamında (ör. Kaggle) use_meteor=True ile açılabilir.
"""
import shutil

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge


def compute_nlg(refs, hyps, use_meteor=False) -> dict:
    """refs, hyps: aynı sırada, temizlenmiş rapor listeleri (ör. 'heart size normal .').

    pycocoevalcap girdiyi {id: [metin]} sözlüğü olarak ister.
    """
    assert len(refs) == len(hyps)
    gts = {i: [r] for i, r in enumerate(refs)}
    res = {i: [h] for i, h in enumerate(hyps)}

    scorers = [(Bleu(4), ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"]),
               (Rouge(), "ROUGE_L"),
               (Cider(), "CIDEr")]
    if use_meteor and shutil.which("java"):
        from pycocoevalcap.meteor.meteor import Meteor
        scorers.insert(1, (Meteor(), "METEOR"))
    elif use_meteor:
        print("Uyarı: Java bulunamadı, METEOR atlandı.")

    out = {}
    for scorer, names in scorers:
        try:
            score, _ = scorer.compute_score(gts, res)
        except Exception as e:  # METEOR'un Java süreci bazen çöker; diğer metrikler devam etsin
            print(f"Uyarı: {names} hesaplanamadı ({type(e).__name__}), atlandı.")
            continue
        if isinstance(names, list):
            out.update({n: s for n, s in zip(names, score)})
        else:
            out[names] = score
    return {k: round(float(v), 4) for k, v in out.items()}
