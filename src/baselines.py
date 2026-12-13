"""Karşılaştırma (baseline) modelleri."""
import numpy as np


def study_vectors(pooled):
    """[N, 2, D] (frontal+lateral) -> [N, D]: iki görüntünün ortalaması, L2 normalize.

    L2 normalize ettikten sonra iki vektörün iç çarpımı = kosinüs benzerliği.
    """
    v = pooled.mean(axis=1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def nearest_neighbor(train_vecs, query_vecs):
    """Her sorgu için en benzer eğitim örneğinin indeksini ve benzerlik skorunu döndürür."""
    sims = query_vecs @ train_vecs.T          # [Q, T] kosinüs benzerlik matrisi
    idx = sims.argmax(axis=1)
    return idx, sims[np.arange(len(idx)), idx]
