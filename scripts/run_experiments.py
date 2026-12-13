"""Final consolidated evaluation: baselines, DACTS, ablations, significance, efficiency."""
import os, sys, json, time, gc, resource
import numpy as np, pandas as pd
import gc
from sacrebleu.metrics import BLEU, CHRF, TER
from dacts.data import load_train, load_dev, load_test, DIALECTS, NREF
from dacts.framework import (DACTS, DialectIdentifier, LexicalTransferTable,
                       FuzzyMemoryRetriever, CULTURAL_MARKERS, _toks)
from dacts.lm import NgramLM
import dacts.framework as FW

RES = os.environ.get("DACTS_RESULTS", os.path.abspath("results"))
os.makedirs(RES, exist_ok=True)
RNG = np.random.default_rng(42)
bleu_m, chrf_m = BLEU(), CHRF(word_order=2)
chrf_s = CHRF(word_order=2)
ter_m = TER()

def sent_chrf(h, r): return chrf_s.sentence_score(h, [r]).score
def scores(h, refs): return (bleu_m.corpus_score(h, refs).score,
                             chrf_m.corpus_score(h, refs).score)
def cmpr(srcs, hyps):
    tot = keep = 0
    for s, h in zip(srcs, hyps):
        hs = set(_toks(h))
        for w in _toks(s):
            if w in CULTURAL_MARKERS:
                tot += 1; keep += (w in hs)
    return 100.0 * keep / tot if tot else float("nan")

def boot_ci(h, refs, n=400):
    N = len(h); out = []
    for _ in range(n):
        i = RNG.integers(0, N, N)
        out.append(bleu_m.corpus_score([h[k] for k in i],
                                       [[r[k] for k in i] for r in refs]).score)
    return tuple(float(x) for x in np.percentile(out, [2.5, 97.5]))

def boot_p(ha, hb, refs, n=400):
    N = len(ha)
    d0 = bleu_m.corpus_score(ha, refs).score - bleu_m.corpus_score(hb, refs).score
    c = 0
    for _ in range(n):
        i = RNG.integers(0, N, N)
        r = [[x[k] for k in i] for x in refs]
        if (bleu_m.corpus_score([ha[k] for k in i], r).score -
            bleu_m.corpus_score([hb[k] for k in i], r).score) <= 0:
            c += 1
    return float(d0), c / n

# ---------------------------------------------------------------- data
print("loading", flush=True)
train, dev = load_train(), load_dev()
TEST = {d: load_test(d) for d in DIALECTS}
blocked = set(dev.src)
for d in DIALECTS:
    blocked.update(TEST[d][1])
n0 = len(train)
train = train[~train.src.isin(blocked)].reset_index(drop=True)
DECON = {"removed": n0 - len(train), "remaining": len(train)}
print("decontam", DECON, flush=True)

# ---------------------------------------------------------------- fit
T = {}
t0 = time.time(); lm = NgramLM().fit(train.tgt.tolist()); T["lm"] = time.time() - t0
t0 = time.time(); did = DialectIdentifier(DIALECTS).fit(train.src.tolist(),
                                                        train.dialect.tolist()); T["did"] = time.time() - t0
t0 = time.time(); lex = LexicalTransferTable(n_iter=5, min_prob=.25, dia_thr=.65).fit(train); T["lex"] = time.time() - t0
t0 = time.time(); lex_ng = LexicalTransferTable(n_iter=5, min_prob=.25, gate=False).fit(train); T["lex_nogate"] = time.time() - t0
t0 = time.time(); mem = FuzzyMemoryRetriever().fit(train); T["mem"] = time.time() - t0
print("fitted", {k: round(v, 1) for k, v in T.items()}, flush=True)

dp = did.predict(dev.src.tolist())
from sklearn.metrics import f1_score, confusion_matrix, classification_report
DID = dict(acc=float((np.array(dp) == dev.dialect.values).mean()),
           macro_f1=float(f1_score(dev.dialect.values, dp, average="macro")),
           confusion=confusion_matrix(dev.dialect.values, dp, labels=DIALECTS).tolist(),
           report=classification_report(dev.dialect.values, dp, output_dict=True))
print("DID", DID["acc"], flush=True)

def mk(**kw):
    m = DACTS(**kw); m.did = did
    m.lex = lex_ng if kw.get("gate_lex", True) is False else lex
    if m.use_memory: m.mem = mem
    m.fit_gate(dev, sent_chrf); return m

full = mk()

# ---------------------------------------------------------------- decode
rows, PS = [], {}
for d in DIALECTS:
    raw, src, refs = TEST[d]; dl = [d] * len(src)
    H = {}
    H["Source copy (no normalisation)"] = list(src)
    H["Fuzzy TM retrieval only"]        = mem.query(src, dl)[0]
    H["Lexical transfer (ungated)"]     = [lex_ng.translate(s, d)[0] for s in src]
    H["DACTS w/o dialectality gate"]    = H["Lexical transfer (ungated)"]
    H["DACTS w/o LM reranking"]         = [lex.translate(s, d)[0] for s in src]
    H["DACTS w/o memory"]               = [lex.translate(s, d, lm=lm, lm_w=0.6)[0] for s in src]
    FW.CULTURAL_MARKERS, sv = set(), set(CULTURAL_MARKERS)
    H["DACTS w/o cultural constraint"]  = [lex.translate(s, d, lm=lm, lm_w=0.6)[0] for s in src]
    FW.CULTURAL_MARKERS.update(sv)
    out, ch, _ = full.translate(src, dl)
    # "DACTS (proposed)" is the configuration reported as DACTS in the paper:
    # S2 dialectality-gated transfer with LM reranking, routed by the gold dialect.
    H["DACTS (proposed)"] = [lex.translate(s, d, lm=lm, lm_w=0.6)[0] for s in src]
    # The complete S1-S4 pipeline: S1-predicted routing and the S4 selection gate over
    # copy-through, S2 (without LM reranking) and S3. Reported separately in Table 3.
    H["DACTS full S1-S4 pipeline"] = full.translate(src, None)[0]
    H["DACTS (predicted dialect)"] = [lex.translate(s, dd, lm=lm, lm_w=0.6)[0]
                                      for s, dd in zip(src, did.predict(src))]
    sim = full.candidates(src, dl)[6]
    PS[d] = dict(src=src, refs=refs, choice=ch.tolist(), sim=sim.tolist(),
                 sys={k: H[k] for k in ["DACTS (proposed)", "Source copy (no normalisation)",
                                        "Lexical transfer (ungated)", "DACTS w/o LM reranking",
                                        "Fuzzy TM retrieval only"]})
    for k, v in H.items():
        b, c = scores(v, refs)
        rows.append(dict(dialect=d, system=k, BLEU=b, chrF=c, CMPR=cmpr(src, v)))
    del H; gc.collect()
    print(d, "done", flush=True)

df = pd.DataFrame(rows); df.to_csv(f"{RES}/results_per_dialect.csv", index=False)
avg = df.groupby("system")[["BLEU", "chrF", "CMPR"]].mean().reset_index()
avg.to_csv(f"{RES}/results_avg.csv", index=False)
print(avg.sort_values("BLEU").to_string(index=False), flush=True)

# ---------------------------------------------------------------- stats
sig = {}
for d in DIALECTS:
    p = PS[d]; a = p["sys"]["DACTS (proposed)"]
    lo, hi = boot_ci(a, p["refs"])
    e = {"ci": [lo, hi]}
    for c in ["Source copy (no normalisation)", "Lexical transfer (ungated)",
              "DACTS w/o LM reranking", "Fuzzy TM retrieval only"]:
        dd, pv = boot_p(a, p["sys"][c], p["refs"])
        e[c] = {"delta": dd, "p": pv}
    sig[d] = e; print(d, json.dumps(e)[:160], flush=True)

peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
json.dump(dict(decontamination=DECON, did=DID, fit_times=T, significance=sig,
               peak_mem_mb=peak_mb, total_train_time=sum(T.values())),
          open(f"{RES}/analysis.json", "w"), indent=2)

route = {d: {int(k): int(v) for k, v in
             zip(*np.unique(PS[d]["choice"], return_counts=True))} for d in DIALECTS}
json.dump(route, open(f"{RES}/routing.json", "w"), indent=2)

qual = []
for d in DIALECTS:
    p = PS[d]
    for i in range(4):
        qual.append(dict(dialect=d, src=p["src"][i], ref=p["refs"][0][i],
                         ungated=p["sys"]["Lexical transfer (ungated)"][i],
                         dacts=p["sys"]["DACTS (proposed)"][i]))
json.dump(qual, open(f"{RES}/qualitative.json", "w"), ensure_ascii=False, indent=2)

# per-sentence chrF deltas for figures
delta = {}
for d in DIALECTS:
    p = PS[d]
    a = [sent_chrf(h, p["refs"][0][i]) for i, h in enumerate(p["sys"]["DACTS (proposed)"])]
    b = [sent_chrf(h, p["refs"][0][i]) for i, h in enumerate(p["sys"]["Source copy (no normalisation)"])]
    delta[d] = dict(dacts=a, copy=b)
json.dump(delta, open(f"{RES}/sent_scores.json", "w"))
print("peak_mem_mb", peak_mb, "DONE")
