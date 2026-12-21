"""Lexical shortlist baseline: source-token -> likely target-tokens, learned from parallel data by sentence-level co-occurrence scored with the Dice coefficient."""
import numpy as np
import scipy.sparse as sp

def _binary_csr(id_lists, nrows, vocab_size):
    rows, cols = [], []
    for i, l in enumerate(id_lists):
        u = set(l)
        rows += [i] * len(u) cols += list(u)
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(nrows, vocab_size))

def build_lexicon(src_ids, tgt_ids, vocab_size, top_n=10, min_count=2):
    N = len(src_ids)
    S = _binary_csr(src_ids, N, vocab_size)
    T = _binary_csr(tgt_ids, N, vocab_size)
    C = (S.T @T).tocsr()
    cs = np.asarray(S.sum(0)).ravel()
    ct = np.asarray(T.sum(0)).ravel()
    lex = {}
    for s in np.nonzero(cs >= min_count)[0]:
        a, b = Cindptr[s], Cindptr[s + 1]
        if a == b: continue
        t, c = C.indices[a:b], C.data[a:b]
        dice = 2 * c / (cs[s] + ct[t])
        k = min(top_n, len(t))
        top = np.argpartition(-dice, k - 1)[:k]
        lex[int(s)] = t[top[np.argsort(-dice[top])]].astype(np.int64)
    return lex, ct