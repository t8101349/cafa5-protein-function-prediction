# CAFA 5 - self-contained Kaggle pipeline (single run, end-to-end).
# Paste each "# %%" block into its own Kaggle notebook cell, or Import this .ipynb.
# Settings: Accelerator = GPU, Internet = ON (to download ESM-2 weights + diamond).
# Add the competition data to the notebook; confirm the DATA path in CELL 1.

# %% [CELL 1] paths, imports, GO DAG, metric -------------------------------
import os, sys, glob, subprocess, shutil
from collections import defaultdict
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split

# NOTE: competition data mounts here; if your path differs, fix this one line.
DATA = "/kaggle/input/competitions/cafa-5-protein-function-prediction"
WORK = "/kaggle/working"
TRAIN_FASTA = f"{DATA}/Train/train_sequences.fasta"
TRAIN_TERMS = f"{DATA}/Train/train_terms.tsv"
OBO         = f"{DATA}/Train/go-basic.obo"
TRAIN_TAX   = f"{DATA}/Train/train_taxonomy.tsv"
TEST_FASTA  = f"{DATA}/Test (Targets)/testsuperset.fasta"
TEST_TAX    = f"{DATA}/Test (Targets)/testsuperset-taxon-list.tsv"
IA_FILE     = f"{DATA}/IA.txt"
ASPECTS = ["BPO", "CCO", "MFO"]
TOP_TERMS = {"BPO": 1500, "CCO": 800, "MFO": 1000}
MAX_PER_PROTEIN = 1500
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| data exists:", os.path.exists(TRAIN_FASTA))


def parse_obo(path):
    ns, parents = {}, defaultdict(set)
    cur = cur_ns = None; cur_par = set(); obsolete = False
    def flush():
        if cur and not obsolete:
            if cur_ns: ns[cur] = cur_ns
            parents[cur] |= cur_par
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line == "[Term]" or (line.startswith("[") and line.endswith("]")):
                flush(); cur = cur_ns = None; cur_par = set(); obsolete = False
            elif line.startswith("id: GO:"):       cur = line[4:].strip()
            elif line.startswith("namespace: "):    cur_ns = line[11:].strip()
            elif line.startswith("is_obsolete: true"): obsolete = True
            elif line.startswith("is_a: GO:"):       cur_par.add(line.split()[1].strip())
            elif line.startswith("relationship: part_of GO:"): cur_par.add(line.split()[2].strip())
        flush()
    return ns, dict(parents)


class GODag:
    def __init__(self, path):
        self.ns, self.parents = parse_obo(path); self._c = {}
    def ancestors(self, t):
        if t in self._c: return self._c[t]
        seen, stack = set(), [t]
        while stack:
            x = stack.pop()
            if x in seen: continue
            seen.add(x); stack.extend(self.parents.get(x, ()))
        self._c[t] = seen; return seen
    def propagate_terms(self, terms):
        out = set()
        for t in terms: out |= self.ancestors(t)
        return out
    def ancestor_pairs(self, vocab):
        idx = {t: i for i, t in enumerate(vocab)}; pairs = []
        for t, ci in idx.items():
            for a in self.ancestors(t):
                ai = idx.get(a)
                if ai is not None: pairs.append((ci, ai))
        return np.asarray(pairs, dtype=np.int64)
    @staticmethod
    def propagate_scores(scores, pairs):
        out = scores.copy()
        np.maximum.at(out, (slice(None), pairs[:, 1]), scores[:, pairs[:, 0]])
        return out


def weighted_fmax(y_true, y_score, ia=None, thr=None):
    y_true = np.asarray(y_true, float); y_score = np.asarray(y_score, float)
    V = y_true.shape[1]
    ia = np.ones(V) if ia is None else np.asarray(ia, float)
    thr = np.round(np.arange(0.01, 1.0, 0.01), 2) if thr is None else thr
    w_true = y_true * ia; t_w = w_true.sum(1); n_truth = int((t_w > 0).sum())
    if n_truth == 0: return 0.0
    best = 0.0
    for t in thr:
        pred = y_score >= t
        pp = (pred * ia).sum(1); tp = (pred * w_true).sum(1)
        hp = pp > 0; m = int(hp.sum())
        if m == 0: continue
        pr = (tp[hp] / pp[hp]).sum() / m
        rc = (tp[t_w > 0] / t_w[t_w > 0]).sum() / n_truth
        f = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
        best = max(best, f)
    return best


# %% [CELL 2] data loaders + submission writer -----------------------------
def read_fasta(path):
    seqs, pid, buf = {}, None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if pid is not None: seqs[pid] = "".join(buf)
                pid = line[1:].split()[0]; buf = []
            else: buf.append(line)
        if pid is not None: seqs[pid] = "".join(buf)
    return seqs


def load_terms():
    df = pd.read_csv(TRAIN_TERMS, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    ren = {}
    for c in df.columns:
        cl = c.lower()
        if cl.startswith("entry"): ren[c] = "EntryID"
        elif cl == "term" or cl.startswith("go"): ren[c] = "term"
        elif cl.startswith("aspect"): ren[c] = "aspect"
    return df.rename(columns=ren)[["EntryID", "term", "aspect"]]


def build_vocab(terms, dag, aspect):
    sub = terms[terms.aspect == aspect]; counts = defaultdict(int)
    for _, grp in sub.groupby("EntryID")["term"]:
        for t in dag.propagate_terms(grp): counts[t] += 1
    return sorted(counts, key=counts.get, reverse=True)[:TOP_TERMS[aspect]]


def label_matrix(terms, dag, aspect, vocab, proteins):
    vi = {t: i for i, t in enumerate(vocab)}; pi = {p: i for i, p in enumerate(proteins)}
    Y = np.zeros((len(proteins), len(vocab)), np.float32)
    sub = terms[terms.aspect == aspect]
    for pid, grp in sub.groupby("EntryID")["term"]:
        i = pi.get(pid)
        if i is None: continue
        for t in dag.propagate_terms(grp):
            j = vi.get(t)
            if j is not None: Y[i, j] = 1.0
    return Y


def load_ia(vocab):
    w = np.ones(len(vocab))
    if not os.path.exists(IA_FILE): return w
    ia = {}
    with open(IA_FILE) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 2:
                try: ia[p[0]] = float(p[1])
                except ValueError: pass
    for i, t in enumerate(vocab):
        if t in ia: w[i] = ia[t]
    return w


def write_submission(path, proteins, blocks, min_score=1e-3):
    """Tab-separated, no header, GO: prefix, <=MAX terms/protein. No quoting."""
    per = [dict() for _ in proteins]
    for vocab, sc in blocks:
        for j, term in enumerate(vocab):
            col = sc[:, j]
            for i in np.where(col >= min_score)[0]:
                s = float(col[i])
                if s > per[i].get(term, 0.0): per[i][term] = s
    with open(path, "w") as fh:
        for i, pid in enumerate(proteins):
            for term, s in sorted(per[i].items(), key=lambda kv: -kv[1])[:MAX_PER_PROTEIN]:
                fh.write(f"{pid}\t{term}\t{round(s, 3)}\n")
    print("wrote", path)


print("loading DAG + data ...")
dag = GODag(OBO)
terms = load_terms()
train_seqs = read_fasta(TRAIN_FASTA)
test_seqs = read_fasta(TEST_FASTA)
train_ids = sorted(train_seqs); test_ids = sorted(test_seqs)
print(f"train={len(train_ids)} test={len(test_ids)} terms={len(terms)}")


# %% [CELL 3] naive baseline (CPU) -> sanity submission --------------------
blocks = []
for aspect in ASPECTS:
    vocab = build_vocab(terms, dag, aspect); ia = load_ia(vocab)
    Y = label_matrix(terms, dag, aspect, vocab, train_ids)
    tr, va = train_test_split(np.arange(len(train_ids)), test_size=0.1, random_state=SEED)
    f = weighted_fmax(Y[va], np.tile(Y[tr].mean(0), (len(va), 1)), ia)
    print(f"[{aspect}] Fmax(naive)={f:.4f}")
    blocks.append((vocab, np.tile(Y.mean(0), (len(test_ids), 1)).astype(np.float32)))
write_submission(f"{WORK}/submission_naive.tsv", test_ids, blocks)
del blocks


# %% [CELL 3b] per-taxon naive prior (CPU) ---------------------------------
# Species-conditioned term frequency, smoothed toward the global frequency.
ALPHA = 50.0   # higher => trust global freq more for rare/unseen taxa

def load_taxonomy(path):
    # encoding="latin1": some taxon-list rows contain non-UTF8 bytes
    df = pd.read_csv(path, sep="\t", header=None, dtype=str, encoding="latin1")
    if not str(df.iloc[0, 1]).strip().isdigit():   # drop a header row if present
        df = df.iloc[1:]
    return dict(zip(df.iloc[:, 0].str.strip(), df.iloc[:, 1].str.strip()))

train_tax = load_taxonomy(TRAIN_TAX)
test_tax  = load_taxonomy(TEST_TAX)
print(f"taxa: train={len(set(train_tax.values()))} test={len(set(test_tax.values()))}")

def taxon_prior(Y, row_tax, query_tax, alpha=ALPHA):
    g = Y.mean(0)
    sums, cnts = {}, {}
    for i, tx in enumerate(row_tax):
        if tx not in sums:
            sums[tx] = np.zeros(Y.shape[1], np.float64); cnts[tx] = 0
        sums[tx] += Y[i]; cnts[tx] += 1
    prior = {tx: (sums[tx] + alpha * g) / (cnts[tx] + alpha) for tx in sums}
    out = np.empty((len(query_tax), Y.shape[1]), np.float32)
    for r, tx in enumerate(query_tax):
        out[r] = prior.get(tx, g)
    return out

tax_blocks = []
for aspect in ASPECTS:
    vocab = build_vocab(terms, dag, aspect); ia = load_ia(vocab)
    Y = label_matrix(terms, dag, aspect, vocab, train_ids)
    row_tax = [train_tax.get(p, "NA") for p in train_ids]
    tr, va = train_test_split(np.arange(len(train_ids)), test_size=0.1, random_state=SEED)
    f_tax = weighted_fmax(Y[va], taxon_prior(Y[tr], [row_tax[i] for i in tr],
                                             [row_tax[i] for i in va]), ia)
    f_glob = weighted_fmax(Y[va], np.tile(Y[tr].mean(0), (len(va), 1)), ia)
    print(f"[{aspect}] Fmax taxon-prior={f_tax:.4f}  vs global-naive={f_glob:.4f}")
    q_tax = [test_tax.get(p, "NA") for p in test_ids]
    tax_blocks.append((vocab, taxon_prior(Y, row_tax, q_tax)))


# %% [CELL 4] ESM-2 embeddings (GPU, hours) --------------------------------
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers", "sentencepiece"], check=False)
from transformers import AutoTokenizer, AutoModel

ESM_NAME = "facebook/esm2_t33_650M_UR50D"   # -> esm2_t36_3B_UR50D if VRAM allows

@torch.no_grad()
def embed_esm(seqs, batch_size=8, max_len=1022):
    tok = AutoTokenizer.from_pretrained(ESM_NAME)
    model = AutoModel.from_pretrained(ESM_NAME).to(DEVICE).eval().half()
    ids = list(seqs); out = []
    for i in range(0, len(ids), batch_size):
        chunk = ids[i:i + batch_size]
        enc = tok([seqs[p][:max_len] for p in chunk], return_tensors="pt",
                  padding=True, truncation=True, max_length=max_len).to(DEVICE)
        rep = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        pooled = (rep * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(pooled.float().cpu().numpy())
        if i % (batch_size * 50) == 0: print(f"  {i}/{len(ids)}", end="\r")
    return ids, np.concatenate(out)

# ids saved WITH the matrix so downstream can realign by id (see load_aligned).
ids_tr, Xtr = embed_esm(train_seqs)
np.savez_compressed(f"{WORK}/emb_train.npz", ids=np.array(ids_tr), X=Xtr)
ids_te, Xte = embed_esm(test_seqs)
np.savez_compressed(f"{WORK}/emb_test.npz", ids=np.array(ids_te), X=Xte)
print("\nembeddings:", Xtr.shape, Xte.shape)


# %% [CELL 5] per-aspect MLP -> predictions --------------------------------
# CRITICAL: embeddings are saved in FASTA order but labels use sorted ids.
# load_aligned reorders each embedding matrix to match `order` by protein id,
# so Xtr[i] <-> train_ids[i] <-> Y[i] and Xte[i] <-> test_ids[i]. Skipping this
# trains on mismatched (feature,label) pairs -> near-zero leaderboard score.
def load_aligned(path, order):
    d = np.load(path, allow_pickle=True)
    ids = list(d["ids"]); X = d["X"].astype(np.float32)
    pos = {p: i for i, p in enumerate(ids)}
    missing = [p for p in order if p not in pos]
    assert not missing, f"{len(missing)} ids without embedding, e.g. {missing[:3]}"
    X = X[[pos[p] for p in order]]
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

Xtr = load_aligned(f"{WORK}/emb_train.npz", train_ids)
Xte = load_aligned(f"{WORK}/emb_test.npz",  test_ids)

class MLP(nn.Module):
    def __init__(self, d_in, d_out, h=1024, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p),
            nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p),
            nn.Linear(h, d_out))
    def forward(self, x): return self.net(x)

def train_mlp(Xt, Yt, Xpred, epochs=20, bs=256, lr=1e-3):
    m = MLP(Xt.shape[1], Yt.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss()
    Xt_t = torch.tensor(Xt, device=DEVICE); Yt_t = torch.tensor(Yt, device=DEVICE)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(Xt_t), device=DEVICE)
        for i in range(0, len(Xt_t), bs):
            idx = perm[i:i + bs]; opt.zero_grad()
            lf(m(Xt_t[idx]), Yt_t[idx]).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(Xpred, device=DEVICE))).cpu().numpy()

mlp_blocks = []
for aspect in ASPECTS:
    vocab = build_vocab(terms, dag, aspect); ia = load_ia(vocab)
    pairs = dag.ancestor_pairs(vocab)
    Y = label_matrix(terms, dag, aspect, vocab, train_ids)
    tr, va = train_test_split(np.arange(len(train_ids)), test_size=0.1, random_state=SEED)
    pva = GODag.propagate_scores(train_mlp(Xtr[tr], Y[tr], Xtr[va]), pairs)
    print(f"[{aspect}] Fmax(mlp)={weighted_fmax(Y[va], pva, ia):.4f}")
    pte = GODag.propagate_scores(train_mlp(Xtr, Y, Xte), pairs)
    mlp_blocks.append((vocab, pte.astype(np.float32)))
write_submission(f"{WORK}/submission_mlp.tsv", test_ids, mlp_blocks)


# %% [CELL 6] (optional) DIAMOND homology label transfer -------------------
subprocess.run(["apt-get", "install", "-y", "-q", "diamond-aligner"], check=False)

def diamond_homology():
    db = f"{WORK}/traindb"
    subprocess.run(["diamond", "makedb", "--in", TRAIN_FASTA, "-d", db], check=True)
    subprocess.run(["diamond", "blastp", "-q", TEST_FASTA, "-d", db,
                    "-o", f"{WORK}/hits.tsv", "--outfmt", "6", "qseqid", "sseqid",
                    "bitscore", "--max-target-seqs", "250", "--evalue", "0.001"], check=True)
    hits = pd.read_csv(f"{WORK}/hits.tsv", sep="\t", header=None, names=["q", "s", "bit"])
    tidx = {p: i for i, p in enumerate(test_ids)}; out = []
    for aspect in ASPECTS:
        vocab = build_vocab(terms, dag, aspect); vi = {t: j for j, t in enumerate(vocab)}
        sub = terms[terms.aspect == aspect]; pt = {}
        for pid, grp in sub.groupby("EntryID")["term"]:
            pt[pid] = [vi[t] for t in dag.propagate_terms(grp) if t in vi]
        sc = np.zeros((len(test_ids), len(vocab)), np.float32); norm = np.zeros(len(test_ids), np.float32)
        for q, s, bit in hits.itertuples(index=False):
            i = tidx.get(q); cols = pt.get(s)
            if i is None or not cols: continue
            sc[i, cols] += bit; norm[i] += bit
        norm[norm == 0] = 1.0; sc /= norm[:, None]
        out.append((vocab, sc))
    return out

hom_blocks = diamond_homology()


# %% [CELL 7] ensemble + final submission ----------------------------------
W = {"mlp": 0.62, "homology": 0.28, "taxon": 0.10}
final = []
for k, aspect in enumerate(ASPECTS):
    vocab = build_vocab(terms, dag, aspect); pairs = dag.ancestor_pairs(vocab)
    acc = W["mlp"] * mlp_blocks[k][1]; wsum = W["mlp"]
    try:
        acc = acc + W["taxon"] * tax_blocks[k][1]; wsum += W["taxon"]
    except NameError:
        print("WARN: tax_blocks missing (run CELL 3b) -> taxon prior skipped")
    try:
        acc = acc + W["homology"] * hom_blocks[k][1]; wsum += W["homology"]
    except NameError:
        print("WARN: hom_blocks missing (run CELL 6) -> homology skipped")
    acc = GODag.propagate_scores(acc / wsum, pairs)
    final.append((vocab, acc))

write_submission(f"{WORK}/submission.tsv", test_ids, final, min_score=0.01)

print("\nfinal format check (must be 3 tab-separated cols, NO surrounding quotes):")
with open(f"{WORK}/submission.tsv") as f:
    for _ in range(5):
        print(repr(f.readline().rstrip("\n")))
print("\nsubmit -> /kaggle/working/submission.tsv")
