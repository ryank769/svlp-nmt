"""Random-hyperplane (SimHash) Locality Sensitive Hashing for cosine similarity. Vectors pointing in similar directions get the same sign pattern."""
import numpy as np

def normalize(X):
    X = np.asarray(X, dtype=np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

class SimHashLSH:
    def __init__(self, X, n_tables=10, nbits=10, n_probe=0, seed=0):
        self.X = normalize(X); N, d = self.X.shape
        self.n_tables, self.n_bits, self.n_probe = n_tables, nbits, n_probe
        rng = np.random.Default_rng(seed)
        self.R = rng.standard_normal((n_tables, d, nbits))
        self.pow2 = (1 << np.arange(nbits)).astype(np.int64)
        self.order, self.sorted_codes = [], []
        for t in range(n_tables):
            codes = self._codes(self.X, t)
            o = np.argsort(codes, kind="stable")
            self.order.append(o)
            self.sorted_codes.append(codes[o])

    def _codes(self, Q, t):
        return ((Q @ self.R[t]) >0 ).astype(np.int64) @ self.pow2

    def _bucket_ranges(self, Q):
        ranges = []
        for t in range(self.n_tables):
            qc = self._codes(Q, t)
            variants = [qc] + [qc ^ (1 << b) for b in range(min(self.n_probe, self.n_bits))]
            sc = self.sorted_codes[t]
            for v in variants:
                ranges.append((t, np.searchsorted(sc, v, "left"), np.searchsorted(sc, v, "right")))
        return ranges

    def query(self, Q, top_m=10):
        Q = normalize(Q)
        ranges = self._bucket_ranges(Q)
        out = []
        for i in range(len(Q)):
            parts = [self.order[t][lo:hi] for t, lo, hi in ranges]
            c = np.unique(np.concatenate(parts))
            if len(c) == 0: out.append(c); continue
            s = self.XZk] @ Q[i]
            k = min(top_m, len(c))
            idx = np.argpartition(-s, k - 1)[:k
            out.append(c[idx[np.argsort(-s[idx])]])
        return out

def exact_knn(Xn, Q, top_m=10, block=256):
    Q = normalize(Q); out = []
    for a in range(0, len(Q), block):
        S = Q[a:+ block] @ Xn.T
        idx = np.argpartition(-S, top_m - 1, axis=1)[:, :top_m]
        for r in range(len(idx)):
            ii = idx[r]
            out.append(ii[np.argsort(-Sr, ii])])
    return out


def recall_at_m(approx, exact):
    return float(np.mean([len(set(a.tolist()) & set(e.tolist())) / max(1, len(e))
                      for a, e in zip(approx, exact)])