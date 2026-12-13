import os, sys, json, time, pickle
sys.path.insert(0, sys.argv[1] + "/src"); os.environ["DACTS_DATA"] = sys.argv[1] + "/data"
import numpy as np
from sacrebleu.metrics import BLEU, CHRF
from dacts.data import load_decontaminated, DIALECTS
from dacts.framework import DACTS, DialectIdentifier, LexicalTransferTable, FuzzyMemoryRetriever, CULTURAL_MARKERS, _toks
import dacts.framework as FW
from dacts.lm import NgramLM
OUT = sys.argv[2]
bleu, chrf = BLEU(), CHRF(word_order=2)
def sent_chrf(h, r): return chrf.sentence_score(h, [r]).score
train, dev, TEST, info = load_decontaminated(); print(info, flush=True)
T = {}
t = time.time(); lm = NgramLM().fit(train.tgt.tolist()); T["lm"] = time.time()-t
t = time.time(); did = DialectIdentifier(DIALECTS).fit(train.src.tolist(), train.dialect.tolist()); T["did"] = time.time()-t
t = time.time(); lex = LexicalTransferTable(n_iter=5, min_prob=.25, dia_thr=.65).fit(train); T["lex"] = time.time()-t
t = time.time(); mem = FuzzyMemoryRetriever().fit(train); T["mem"] = time.time()-t
full = DACTS(); full.did = did; full.lex = lex; full.mem = mem
t = time.time(); full.fit_gate(dev, sent_chrf); T["gate"] = time.time()-t
print("fit", {k: round(v,1) for k,v in T.items()}, flush=True)
R = {"fit_times": T, "decont": info}
outs = {}
for d in DIALECTS:
    raw, src, refs = TEST[d]; dl = [d]*len(src)
    H = {}
    H["copy"] = list(src)
    H["reported"] = [lex.translate(s, d, lm=lm, lm_w=0.6)[0] for s in src]   # paper's "DACTS (proposed)"
    pred = did.predict(src)
    H["reported_pred"] = [lex.translate(s, dd, lm=lm, lm_w=0.6)[0] for s, dd in zip(src, pred)]
    o_g, ch_g, _ = full.translate(src, dl);  H["full_gold"] = o_g
    o_p, ch_p, _ = full.translate(src, None); H["full_pred"] = o_p
    H["nolm"] = [lex.translate(s, d)[0] for s in src]
    res = {k: dict(BLEU=bleu.corpus_score(v, refs).score, chrF=chrf.corpus_score(v, refs).score) for k, v in H.items()}
    res["choice_gold"] = {int(k): int(v) for k, v in zip(*np.unique(ch_g, return_counts=True))}
    res["choice_pred"] = {int(k): int(v) for k, v in zip(*np.unique(ch_p, return_counts=True))}
    res["did_test_acc"] = float((pred == np.array(dl)).mean())
    # cultural markers: counts in source, kept with/without lock
    FW.CULTURAL_MARKERS, sv = set(), set(CULTURAL_MARKERS)
    unl = [lex.translate(s, d, lm=lm, lm_w=0.6)[0] for s in src]
    FW.CULTURAL_MARKERS.update(sv)
    tot = keep_l = keep_u = 0; sents_with = 0
    for s, a, u in zip(src, H["reported"], unl):
        ms = [w for w in _toks(s) if w in CULTURAL_MARKERS]
        sents_with += bool(ms); tot += len(ms)
        keep_l += sum(w in set(_toks(a)) for w in ms); keep_u += sum(w in set(_toks(u)) for w in ms)
    res["markers"] = dict(tokens=tot, sentences=sents_with, kept_locked=keep_l, kept_unlocked=keep_u)
    # token-level gate statistic
    toks = [w for s in src for w in _toks(s)]
    below = sum(lex._dia(w) < lex.dia_thr for w in toks); cm = sum(w in CULTURAL_MARKERS for w in toks)
    below_or_cm = sum((w in CULTURAL_MARKERS) or lex._dia(w) < lex.dia_thr for w in toks)
    changed = sum(a != b for s, o in zip(src, H["reported"]) for a, b in zip(_toks(s), _toks(o)))
    res["tokens"] = dict(n=len(toks), below_tau=below, markers=cm, below_tau_or_marker=below_or_cm, changed_reported=changed,
                         in_msa_side=sum(lex.msa_counts[w] > 0 for w in toks))
    R[d] = res; outs[d] = dict(src=src, raw=raw, refs=refs, **{k: H[k] for k in ["copy","reported","full_pred","full_gold","nolm"]}, unlocked=unl)
    print(d, json.dumps({k: (round(v["BLEU"],2), round(v["chrF"],2)) for k, v in res.items() if isinstance(v, dict) and "BLEU" in v}),
          res["choice_gold"], res["choice_pred"], res["did_test_acc"], res["markers"], flush=True)
json.dump(R, open(f"{OUT}/repro.json", "w"), indent=1)
pickle.dump(outs, open(f"{OUT}/outputs.pkl", "wb"))
pickle.dump(dict(train=train, dev=dev), open(f"{OUT}/split.pkl", "wb"))
print("DONE")
