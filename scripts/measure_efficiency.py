"""Clean measurement of the PROPOSED DACTS pipeline only (excludes ablation-only models)."""
import os, sys, time, json, resource
import numpy as np
from dacts.data import load_train, load_dev, load_test, DIALECTS
from dacts.framework import DialectIdentifier, LexicalTransferTable, FuzzyMemoryRetriever, DACTS
from dacts.lm import NgramLM
from sacrebleu.metrics import CHRF
RES = os.environ.get("DACTS_RESULTS", os.path.abspath("results"))
chrf_s = CHRF(word_order=2)

train, dev = load_train(), load_dev()
TEST = {d: load_test(d) for d in DIALECTS}
blocked = set(dev.src)
for d in DIALECTS: blocked.update(TEST[d][1])
train = train[~train.src.isin(blocked)].reset_index(drop=True)

T = {}
t0=time.time(); lm  = NgramLM().fit(train.tgt.tolist());                                  T["MSA trigram LM"]=time.time()-t0
t0=time.time(); did = DialectIdentifier(DIALECTS).fit(train.src.tolist(), train.dialect.tolist()); T["S1 dialect ID"]=time.time()-t0
t0=time.time(); lex = LexicalTransferTable(n_iter=5, min_prob=.25, dia_thr=.65).fit(train); T["S2 lexical transfer"]=time.time()-t0
t0=time.time(); mem = FuzzyMemoryRetriever().fit(train);                                   T["S3 fuzzy memory"]=time.time()-t0
m = DACTS(); m.did=did; m.lex=lex; m.mem=mem
t0=time.time(); m.fit_gate(dev, lambda h,r: chrf_s.sentence_score(h,[r]).score);            T["S4 fusion gate"]=time.time()-t0

train_total = sum(T.values())
# inference throughput over all 8000 test sentences
t0=time.time(); n=0
for d in DIALECTS:
    _, src, _ = TEST[d]
    _ = [lex.translate(s, d, lm=lm, lm_w=0.6)[0] for s in src]; n += len(src)
infer = time.time()-t0
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

out = dict(component_train_times={k: round(v,2) for k,v in T.items()},
           train_total_sec=round(train_total,1),
           peak_mem_mb=round(peak,1),
           inference_total_sec=round(infer,1),
           inference_sent_per_sec=round(n/infer,1),
           n_test=n)
json.dump(out, open(f"{RES}/efficiency.json","w"), indent=2)
print(json.dumps(out, indent=2))
