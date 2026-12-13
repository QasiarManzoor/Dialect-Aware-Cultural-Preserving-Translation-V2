"""Stage 2: regenerate key hypotheses, then run significance tests + figure data."""
import os, sys, json, time, gc, resource
import numpy as np, pandas as pd
from sacrebleu.metrics import BLEU, CHRF
from dacts.data import load_train, load_dev, load_test, DIALECTS
from dacts.framework import DialectIdentifier, LexicalTransferTable, FuzzyMemoryRetriever, _toks
from dacts.lm import NgramLM

RES = os.environ.get("DACTS_RESULTS", os.path.abspath("results"))
RNG = np.random.default_rng(42)
bleu_m, chrf_m = BLEU(), CHRF(word_order=2)
chrf_s = CHRF(word_order=2)

train, dev = load_train(), load_dev()
TEST = {d: load_test(d) for d in DIALECTS}
blocked = set(dev.src)
for d in DIALECTS: blocked.update(TEST[d][1])
n0 = len(train); train = train[~train.src.isin(blocked)].reset_index(drop=True)
DECON = {"removed": n0 - len(train), "remaining": len(train)}

T = {}
t0 = time.time(); lm = NgramLM().fit(train.tgt.tolist()); T["lm"] = time.time() - t0
t0 = time.time(); did = DialectIdentifier(DIALECTS).fit(train.src.tolist(), train.dialect.tolist()); T["did"] = time.time() - t0
t0 = time.time(); lex = LexicalTransferTable(n_iter=5, min_prob=.25, dia_thr=.65).fit(train); T["lex"] = time.time() - t0
t0 = time.time(); lex_ng = LexicalTransferTable(n_iter=5, min_prob=.25, gate=False).fit(train); T["lex_ng"] = time.time() - t0
t0 = time.time(); mem = FuzzyMemoryRetriever().fit(train); T["mem"] = time.time() - t0
print("fitted", flush=True)

dp = did.predict(dev.src.tolist())
from sklearn.metrics import f1_score, confusion_matrix, classification_report
DID = dict(acc=float((np.array(dp) == dev.dialect.values).mean()),
           macro_f1=float(f1_score(dev.dialect.values, dp, average="macro")),
           confusion=confusion_matrix(dev.dialect.values, dp, labels=DIALECTS).tolist(),
           report=classification_report(dev.dialect.values, dp, output_dict=True))

# ---- fast bootstrap via cached per-sentence BLEU sufficient statistics ----
def _stats(hyps, refs):
    """Per-sentence BLEU sufficient stats (correct/total n-gram counts + lengths)."""
    out = []
    for i, h in enumerate(hyps):
        st = bleu_m._extract_corpus_statistics([h], [[r[i]] for r in refs])[0]
        out.append(np.asarray(st, dtype=float))
    return np.vstack(out)

def _bleu_from(S):
    return bleu_m._compute_score_from_stats(list(S.sum(0))).score

def boot_ci(h, refs, n=1000):
    S = _stats(h, refs); N = len(h); o = []
    for _ in range(n):
        o.append(_bleu_from(S[RNG.integers(0, N, N)]))
    return [float(x) for x in np.percentile(o, [2.5, 97.5])]

def boot_p(ha, hb, refs, n=1000):
    A, B = _stats(ha, refs), _stats(hb, refs); N = len(ha)
    d0 = _bleu_from(A) - _bleu_from(B); c = 0
    for _ in range(n):
        i = RNG.integers(0, N, N)
        if (_bleu_from(A[i]) - _bleu_from(B[i])) <= 0: c += 1
    return float(d0), c / n

sig, delta, route, qual = {}, {}, {}, []
for d in DIALECTS:
    raw, src, refs = TEST[d]; dl = [d] * len(src)
    A = [lex.translate(s, d, lm=lm, lm_w=0.6)[0] for s in src]
    Cp = list(src)
    U = [lex_ng.translate(s, d)[0] for s in src]
    NL = [lex.translate(s, d)[0] for s in src]
    TM, sim = mem.query(src, dl)
    e = {"ci": boot_ci(A, refs)}
    for nm, hb in [("Source copy", Cp), ("Lexical transfer (ungated)", U),
                   ("DACTS w/o LM reranking", NL), ("Fuzzy TM retrieval only", TM)]:
        dd, pv = boot_p(A, hb, refs); e[nm] = {"delta": dd, "p": pv}
    sig[d] = e
    delta[d] = dict(dacts=[chrf_s.sentence_score(h, [refs[0][i]]).score for i, h in enumerate(A)],
                    copy=[chrf_s.sentence_score(h, [refs[0][i]]).score for i, h in enumerate(Cp)])
    route[d] = {"mem_above_floor": int((np.asarray(sim) >= 0.75).sum()), "n": len(src)}
    for i in range(4):
        qual.append(dict(dialect=d, src=src[i], ref=refs[0][i], ungated=U[i], dacts=A[i]))
    print(d, json.dumps(e)[:150], flush=True)
    del A, Cp, U, NL, TM; gc.collect()

json.dump(dict(decontamination=DECON, did=DID, fit_times=T, significance=sig,
               peak_mem_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               total_train_time=sum(T.values())),
          open(f"{RES}/analysis.json", "w"), indent=2)
json.dump(delta, open(f"{RES}/sent_scores.json", "w"))
json.dump(route, open(f"{RES}/routing.json", "w"), indent=2)
json.dump(qual, open(f"{RES}/qualitative.json", "w"), ensure_ascii=False, indent=2)
print("DONE")
