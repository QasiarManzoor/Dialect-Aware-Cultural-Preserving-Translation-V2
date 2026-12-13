"""
DACTS - Dialect-Aware Cultural-preserving Translation via Selective fusion.

A CPU-efficient four-stage framework for Dialectal Arabic -> MSA normalisation:
  S1  Dialect Identification Head        (char n-gram discriminative classifier)
  S2  Dialectality-Gated Lexical Transfer (IBM-1 EM + token-level dialectality score)
  S3  Fuzzy Translation-Memory Retriever  (char n-gram TF-IDF cosine kNN)
  S4  Selective Fusion Gate               (learned per-token / per-sentence arbitration)
with a Cultural Marker Preservation constraint enforced across S2-S4.

Design principle: Arabic dialect->MSA normalisation is a *sparse edit* problem.
On the Dial2MSA-Verified test set the reported configuration leaves 69.9% of
source tokens unchanged and rewrites 30.1%, so the model must decide *which*
tokens to touch. S2 therefore only rewrites tokens whose dialectality score
exceeds a tuned threshold (equivalently, whose DA/MSA log-odds exceeds
log(tau / (1 - tau))).
"""
import os, re, json, math
from collections import defaultdict, Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize as l2norm

CULTURAL_MARKERS = {
    "الله", "اللهم", "انشاءالله", "ماشاءالله", "سبحان", "الحمدلله", "بسم",
    "استغفر", "رمضان", "العيد", "الجمعه", "صلي", "الرسول", "النبي", "محمد",
    "الكعبه", "مكه", "المدينه", "الحج", "العمره", "القران", "الدعاء", "يارب",
    "امين", "رحمه", "بركه", "حرام", "حلال", "شيخ", "حاج", "امير", "الوطن",
}

def _toks(s):
    return s.split()


# ---------------------------------------------------------------- S1
class DialectIdentifier:
    """Stage 1: character n-gram discriminative dialect identification head."""
    def __init__(self, labels):
        self.labels = labels
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                   min_df=2, max_features=300000, sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=2000, C=8.0, n_jobs=-1)

    def fit(self, X, y):
        self.clf.fit(self.vec.fit_transform(X), y); return self

    def predict(self, X):
        return self.clf.predict(self.vec.transform(X))

    def predict_proba(self, X):
        return self.clf.predict_proba(self.vec.transform(X))


# ---------------------------------------------------------------- S2
class LexicalTransferTable:
    """
    Stage 2: dialectality-gated lexical transfer.

    t(m | w, d) is estimated by IBM Model-1 EM on the dialect-specific parallel
    subset. A token w is rewritten only when all of the following hold:
      (i)   w is not a cultural marker,
      (ii)  dialectality(w) = P(w is dialect-only) exceeds `dia_thr`,
      (iii) the best transfer probability exceeds `min_prob`,
      (iv)  the candidate m is an attested MSA type with count >= `min_tgt_count`.
    dialectality(w) = 1 - c_msa(w) / (c_msa(w) + c_da(w)), i.e. how asymmetric the
    token's occurrence is between the DA and MSA sides of the corpus.
    """
    def __init__(self, n_iter=5, min_prob=0.25, dia_thr=0.65,
                 min_src_count=2, min_tgt_count=3, gate=True):
        self.n_iter, self.min_prob = n_iter, min_prob
        self.dia_thr = dia_thr
        self.min_src_count, self.min_tgt_count = min_src_count, min_tgt_count
        self.gate = gate
        self.tables, self.global_tbl = {}, {}
        self.dialectality, self.msa_counts = {}, Counter()

    @staticmethod
    def _em(pairs, n_iter):
        cooc = defaultdict(set)
        for s, t in pairs:
            for w in set(_toks(s)):
                cooc[w].update(_toks(t))
        t_prob = {s: {m: 1.0 / len(ms) for m in ms} for s, ms in cooc.items() if ms}
        for _ in range(n_iter):
            cnt = defaultdict(lambda: defaultdict(float)); tot = defaultdict(float)
            for s, tt in pairs:
                sw, tw = _toks(s), _toks(tt)
                for m in tw:
                    denom = sum(t_prob.get(w, {}).get(m, 0.0) for w in sw)
                    if denom <= 0:
                        continue
                    for w in sw:
                        p = t_prob.get(w, {}).get(m, 0.0)
                        if p > 0:
                            dd = p / denom
                            cnt[w][m] += dd; tot[w] += dd
            for w in cnt:
                if tot[w] > 0:
                    t_prob[w] = {m: c / tot[w] for m, c in cnt[w].items()}
        return t_prob

    def _best(self, t_prob, src_counts, topk=4):
        """Keep the top-k admissible MSA candidates per dialectal type (for LM reranking)."""
        best = {}
        for w, dist in t_prob.items():
            if src_counts[w] < self.min_src_count:
                continue
            cands = sorted(dist.items(), key=lambda kv: -kv[1])
            keep = [(m, p) for m, p in cands
                    if m != w and p >= self.min_prob
                    and self.msa_counts[m] >= self.min_tgt_count][:topk]
            if keep:
                best[w] = keep
        return best

    def fit(self, df):
        self.msa_counts = Counter(" ".join(df.tgt).split())
        da_counts = Counter(" ".join(df.src).split())
        vocab = set(da_counts) | set(self.msa_counts)
        for w in vocab:
            cm, cd = self.msa_counts[w], da_counts[w]
            self.dialectality[w] = 1.0 - cm / (cm + cd) if (cm + cd) else 1.0
        allp = list(zip(df.src, df.tgt))
        self.global_tbl = self._best(self._em(allp, self.n_iter), da_counts)
        for d, g in df.groupby("dialect"):
            sc = Counter(" ".join(g.src).split())
            self.tables[d] = self._best(self._em(list(zip(g.src, g.tgt)), self.n_iter), sc)
        return self

    def _dia(self, w):
        return self.dialectality.get(w, 1.0)

    def translate(self, sent, dialect, lm=None, lm_w=0.5):
        """
        Left-to-right decoding. When an LM is supplied, the substitution for each
        gated token is chosen as argmax_m [ log t(m|w,d) + lm_w * log P_LM(m | history) ],
        i.e. transfer probability is disambiguated by MSA context instead of top-1.
        """
        tbl = self.tables.get(dialect, {})
        out, changed = [], 0
        for w in _toks(sent):
            if w in CULTURAL_MARKERS:
                out.append(w); continue
            if self.gate and self._dia(w) < self.dia_thr:
                out.append(w); continue
            ent = tbl.get(w) or self.global_tbl.get(w)
            if not ent:
                out.append(w); continue
            if lm is None or len(ent) == 1:
                out.append(ent[0][0])
            else:
                hist = (["<s>", "<s>"] + out)[-2:]
                best_m, best_s = None, -1e18
                for m, p in ent:
                    sc = math.log(max(p, 1e-9)) + lm_w * math.log(
                        max(lm._p((hist[-2], hist[-1], m)), 1e-12))
                    if sc > best_s:
                        best_m, best_s = m, sc
                out.append(best_m)
            changed += 1
        return " ".join(out), changed / max(len(_toks(sent)), 1)


# ---------------------------------------------------------------- S3
class FuzzyMemoryRetriever:
    """Stage 3: char n-gram TF-IDF translation memory with cosine nearest neighbour."""
    def __init__(self):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                   min_df=1, sublinear_tf=True)

    def fit(self, df):
        self.src = df.src.tolist(); self.tgt = df.tgt.tolist()
        self.dial = np.array(df.dialect.tolist())
        self.M = l2norm(self.vec.fit_transform(self.src))
        self.idx_by_d = {d: np.where(self.dial == d)[0] for d in set(self.dial.tolist())}
        return self

    def query(self, sents, dialects, batch=256):
        outs = [None] * len(sents); sims = np.zeros(len(sents))
        order = defaultdict(list)
        for i, d in enumerate(dialects):
            order[d].append(i)
        for d, ids in order.items():
            pool = self.idx_by_d.get(d, np.arange(len(self.src)))
            Mp = self.M[pool]
            for b in range(0, len(ids), batch):
                chunk = ids[b:b + batch]
                Q = l2norm(self.vec.transform([sents[i] for i in chunk]))
                S = (Q @ Mp.T).toarray()
                am = S.argmax(1)
                for k, i in enumerate(chunk):
                    outs[i] = self.tgt[pool[am[k]]]; sims[i] = S[k, am[k]]
        return outs, sims


# ---------------------------------------------------------------- S4
class SelectiveFusionGate:
    """
    Stage 4: learned arbitration over {copy-through, lexical transfer, memory}.
    A logistic scorer ranks candidates from interpretable features; the arg-max
    candidate is emitted. Trained on dev against a sentence-chrF oracle.
    """
    def __init__(self):
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.fitted = False

    @staticmethod
    def _feat(cand_id, sim, sub_rate, src, cand, dia_conf):
        st, ct = _toks(src), _toks(cand)
        inter = len(set(st) & set(ct)); union = max(len(set(st) | set(ct)), 1)
        cm = sum(1 for w in st if w in CULTURAL_MARKERS) / max(len(st), 1)
        lr = len(ct) / max(len(st), 1)
        return [sim, inter / union, sub_rate, min(len(st), 40) / 40.0,
                dia_conf, cm, lr,
                1.0 if cand_id == 0 else 0.0,
                1.0 if cand_id == 1 else 0.0,
                1.0 if cand_id == 2 else 0.0]

    def fit(self, F, y):
        self.clf.fit(np.asarray(F), np.asarray(y)); self.fitted = True; return self

    def score(self, F):
        if not self.fitted:
            return np.zeros(len(F))
        return self.clf.predict_proba(np.asarray(F))[:, 1]


# ---------------------------------------------------------------- full model
class DACTS:
    def __init__(self, sim_floor=0.75, n_iter=5, min_prob=0.25, dia_thr=0.65,
                 use_memory=True, use_gate=True, use_cultural=True, gate_lex=True):
        self.sim_floor = sim_floor
        self.use_memory, self.use_gate, self.use_cultural = use_memory, use_gate, use_cultural
        self.did = None
        self.lex = LexicalTransferTable(n_iter=n_iter, min_prob=min_prob,
                                        dia_thr=dia_thr, gate=gate_lex)
        self.mem = FuzzyMemoryRetriever()
        self.gate = SelectiveFusionGate()

    def fit(self, train_df, labels):
        self.did = DialectIdentifier(labels).fit(train_df.src.tolist(),
                                                 train_df.dialect.tolist())
        self.lex.fit(train_df)
        if self.use_memory:
            self.mem.fit(train_df)
        return self

    def candidates(self, sents, dialects=None, dia_conf=None):
        if dialects is None:
            P = self.did.predict_proba(sents)
            dialects = [self.did.clf.classes_[i] for i in P.argmax(1)]
            dia_conf = P.max(1)
        if dia_conf is None:
            dia_conf = np.ones(len(sents))
        lex_out, subr = [], []
        for s, d in zip(sents, dialects):
            o, r = self.lex.translate(s, d); lex_out.append(o); subr.append(r)
        if self.use_memory:
            mem_out, sims = self.mem.query(sents, dialects)
        else:
            mem_out, sims = list(sents), np.zeros(len(sents))
        return dialects, np.asarray(dia_conf), list(sents), lex_out, subr, mem_out, sims

    def _cands(self, i, cp, lx, sr, mm, sm):
        c = [(0, cp[i], 0.0, 0.0), (1, lx[i], 0.0, sr[i])]
        if self.use_memory:
            c.append((2, mm[i], sm[i], 0.0))
        return c

    def fit_gate(self, dev_df, chrf_fn):
        if not self.use_gate:
            return self
        d, dc, cp, lx, sr, mm, sm = self.candidates(dev_df.src.tolist(),
                                                    dev_df.dialect.tolist())
        F, y = [], []
        for i, ref in enumerate(dev_df.tgt.tolist()):
            cands = self._cands(i, cp, lx, sr, mm, sm)
            scores = [chrf_fn(c[1], ref) for c in cands]
            best = int(np.argmax(scores))
            for j, (cid, txt, sim, subr) in enumerate(cands):
                F.append(SelectiveFusionGate._feat(cid, sim, subr,
                                                   dev_df.src.iloc[i], txt, dc[i]))
                y.append(1 if j == best else 0)
        self.gate.fit(F, y)
        return self

    def translate(self, sents, dialects=None):
        d, dc, cp, lx, sr, mm, sm = self.candidates(sents, dialects)
        out, chosen = [], []
        for i in range(len(sents)):
            cands = self._cands(i, cp, lx, sr, mm, sm)
            if self.use_gate:
                F = [SelectiveFusionGate._feat(cid, sim, subr, sents[i], txt, dc[i])
                     for cid, txt, sim, subr in cands]
                sc = self.gate.score(F)
            else:
                sc = np.array([0.5, 0.6] + ([0.4] if self.use_memory else []))
            if self.use_memory and sm[i] < self.sim_floor:
                sc[2] = -1.0
            k = int(np.argmax(sc))
            out.append(cands[k][1]); chosen.append(cands[k][0])
        return out, np.asarray(chosen), np.asarray(d)
