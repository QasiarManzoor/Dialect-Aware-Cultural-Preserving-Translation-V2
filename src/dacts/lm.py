"""Kneser-Ney-style interpolated trigram LM over the MSA side (pure NumPy/dict, CPU)."""
import math
from collections import Counter, defaultdict

class NgramLM:
    def __init__(self, order=3, d=0.75):
        self.order, self.d = order, d
        self.c = [Counter() for _ in range(order + 1)]
        self.ctx = [Counter() for _ in range(order + 1)]
        self.V = 0

    def fit(self, sents):
        for s in sents:
            t = ["<s>"] * (self.order - 1) + s.split() + ["</s>"]
            for n in range(1, self.order + 1):
                for i in range(len(t) - n + 1):
                    g = tuple(t[i:i + n])
                    self.c[n][g] += 1
                    if n > 1:
                        self.ctx[n][g[:-1]] += 1
        # prune singleton higher-order grams to bound memory on constrained hosts
        for n in (2, 3):
            if n <= self.order:
                self.c[n] = Counter({g: v for g, v in self.c[n].items() if v > 1})
        self.ctx[3] = Counter({g: v for g, v in self.ctx[3].items() if v > 1}) if self.order >= 3 else self.ctx[3]
        self.V = len(self.c[1]) + 1
        self.tot1 = sum(self.c[1].values())
        return self

    def _cont(self, n, ctx):
        if not hasattr(self, "_cc"):
            self._cc = [defaultdict(int) for _ in range(self.order + 1)]
            for k in range(2, self.order + 1):
                for g in self.c[k]:
                    self._cc[k][g[:-1]] += 1
        return self._cc[n][ctx]

    def _p1(self, w):
        return (self.c[1][(w,)] + 1.0) / (self.tot1 + self.V)

    def _p(self, gram):
        n = len(gram)
        if n == 1:
            return self._p1(gram[0])
        cg, cc = self.c[n][gram], self.ctx[n][gram[:-1]]
        lower = self._p(gram[1:])
        if cc == 0:
            return lower
        disc = max(cg - self.d, 0.0) / cc
        lam = self.d * max(self._cont(n, gram[:-1]), 1) / cc
        return disc + lam * lower

    def logp(self, sent):
        t = ["<s>"] * (self.order - 1) + sent.split() + ["</s>"]
        lp = 0.0
        for i in range(self.order - 1, len(t)):
            lp += math.log(max(self._p(tuple(t[i - self.order + 1:i + 1])), 1e-12))
        return lp

    def score_norm(self, sent):
        n = max(len(sent.split()), 1)
        return self.logp(sent) / n
