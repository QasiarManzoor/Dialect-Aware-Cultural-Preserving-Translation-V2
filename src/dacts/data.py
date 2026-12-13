"""Dial2MSA-Verified loading, cleaning, and corpus statistics."""
import os, re, json, unicodedata
import pandas as pd, numpy as np

# Data root resolution order: $DACTS_DATA -> ./data -> package-relative ../../data
def _default_data_root():
    env = os.environ.get("DACTS_DATA")
    if env:
        return env
    if os.path.isdir("data/train"):
        return os.path.abspath("data")
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))

DATA = _default_data_root()
RES  = os.environ.get("DACTS_RESULTS", os.path.abspath("results"))
DIALECTS = ["egy", "glf", "lev", "mgr"]
NREF = {"egy": 3, "glf": 3, "lev": 2, "mgr": 2}

AR_DIAC = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")
NON_AR  = re.compile(r"[^\u0621-\u064A\u0660-\u0669\s]")
URL     = re.compile(r"(https?://\S+|www\.\S+)")
MENTION = re.compile(r"@\w+")
REPEAT  = re.compile(r"(.)\1{2,}")

def normalize(t):
    """Orthographic normalisation: strip diacritics/tatweel, unify hamza/alef/ya/ta-marbuta."""
    if not isinstance(t, str):
        return ""
    t = unicodedata.normalize("NFKC", t)
    t = URL.sub(" ", t); t = MENTION.sub(" ", t)
    t = AR_DIAC.sub("", t)
    t = re.sub("[\u0622\u0623\u0625\u0671]", "\u0627", t)   # alef variants -> alef
    t = t.replace("\u0649", "\u064a")                        # alef maqsura -> ya
    t = t.replace("\u0629", "\u0647")                        # ta marbuta -> ha
    t = t.replace("\u0624", "\u0648").replace("\u0626", "\u064a")
    t = NON_AR.sub(" ", t)
    t = REPEAT.sub(r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()

def _std(df):
    """Harmonise heterogeneous column names across the four dialect files."""
    conf = [c for c in df.columns if "confidence" in c]
    df["confidence"] = df[conf[0]].astype(float) if conf else 1.0
    tgt = "msa" if "msa" in df.columns else "msa_verified"
    src = "cleanedtweet2" if "cleanedtweet2" in df.columns else (
          "cleanedtweet" if "cleanedtweet" in df.columns else "tweet")
    df["src_raw"] = df[src]; df["tgt_raw"] = df[tgt]
    return df

def load_train():
    rows = []
    for d in DIALECTS:
        df = pd.read_csv(f"{DATA}/train/{d}_train.csv")
        df = _std(df)
        out = pd.DataFrame({"dialect": d, "src_raw": df["src_raw"].astype(str),
                            "tgt_raw": df["tgt_raw"].astype(str),
                            "confidence": df["confidence"].astype(float), "id": df["id"]})
        rows.append(out)
    df = pd.concat(rows, ignore_index=True)
    df["src"] = df.src_raw.map(normalize); df["tgt"] = df.tgt_raw.map(normalize)
    return df[(df.src.str.len() > 0) & (df.tgt.str.len() > 0)].reset_index(drop=True)

def load_dev():
    rows = []
    for d in DIALECTS:
        df = pd.read_csv(f"{DATA}/dev/{d}_dev.csv")
        df = _std(df)
        rows.append(pd.DataFrame({"dialect": d, "src_raw": df["src_raw"].astype(str),
                                  "tgt_raw": df["tgt_raw"].astype(str), "id": df["id"]}))
    df = pd.concat(rows, ignore_index=True)
    df["src"] = df.src_raw.map(normalize); df["tgt"] = df.tgt_raw.map(normalize)
    return df[(df.src.str.len() > 0) & (df.tgt.str.len() > 0)].reset_index(drop=True)

def load_test(d):
    """Returns (raw_sources, normalised_sources, list_of_reference_lists) for a dialect."""
    p = f"{DATA}/test/{d}"
    cln = [f for f in os.listdir(p) if f.startswith("cln")][0]
    src = [l.rstrip("\n") for l in open(f"{p}/{cln}", encoding="utf-8")]
    refs = []
    for i in range(1, NREF[d] + 1):
        refs.append([l.rstrip("\n") for l in
                     open(f"{p}/gold_msa_{d}_ts{i}.txt", encoding="utf-8")])
    n = min([len(src)] + [len(r) for r in refs])
    src, refs = src[:n], [r[:n] for r in refs]
    return src, [normalize(s) for s in src], refs

def compute_corpus_stats():
    os.makedirs(RES, exist_ok=True)
    tr, dv = load_train(), load_dev()
    stats = {}
    for d in DIALECTS:
        s = tr[tr.dialect == d]
        src_t = s.src.str.split().map(len); tgt_t = s.tgt.str.split().map(len)
        te_src, _, te_refs = load_test(d)
        stats[d] = dict(train_pairs=int(len(s)), unique_src=int(s.src.nunique()),
                        dev_pairs=int((dv.dialect == d).sum()),
                        test_src=len(te_src), test_refs=NREF[d],
                        src_tok_mean=round(float(src_t.mean()), 2),
                        tgt_tok_mean=round(float(tgt_t.mean()), 2),
                        src_vocab=len(set(" ".join(s.src).split())),
                        tgt_vocab=len(set(" ".join(s.tgt).split())),
                        mean_conf=round(float(s.confidence.mean()), 4))
        # lexical overlap with MSA side
        sv = set(" ".join(s.src).split()); tv = set(" ".join(s.tgt).split())
        stats[d]["oov_rate"] = round(len(sv - tv) / max(len(sv), 1), 4)
    json.dump(stats, open(f"{RES}/corpus_stats.json", "w"), indent=2)
    tr.to_parquet(f"{RES}/train.parquet"); dv.to_parquet(f"{RES}/dev.parquet")
    return stats


def load_decontaminated():
    """Training set with every pair whose source also occurs in dev/test removed."""
    train, dev = load_train(), load_dev()
    test = {d: load_test(d) for d in DIALECTS}
    blocked = set(dev.src)
    for d in DIALECTS:
        blocked.update(test[d][1])
    n0 = len(train)
    train = train[~train.src.isin(blocked)].reset_index(drop=True)
    return train, dev, test, {"removed": n0 - len(train), "remaining": len(train)}


if __name__ == "__main__":
    print(json.dumps(compute_corpus_stats(), indent=2))
