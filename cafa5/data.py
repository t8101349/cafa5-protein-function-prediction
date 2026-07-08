"""Loading CAFA 5 data + building per-aspect label matrices."""
import numpy as np
import pandas as pd

from . import config as C
from .godag import GODag


def read_fasta(path):
    """Return dict {protein_id: sequence}. Header id = first whitespace token."""
    seqs, pid, buf = {}, None, []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if pid is not None:
                    seqs[pid] = "".join(buf)
                pid = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if pid is not None:
            seqs[pid] = "".join(buf)
    return seqs


def load_train_terms(experimental_only=False):
    """train_terms.tsv -> DataFrame[EntryID, term, aspect]."""
    df = pd.read_csv(C.TRAIN_TERMS, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    # canonical column names vary slightly; normalise
    ren = {}
    for c in df.columns:
        cl = c.lower()
        if cl.startswith("entry"):
            ren[c] = "EntryID"
        elif cl == "term" or cl.startswith("go"):
            ren[c] = "term"
        elif cl.startswith("aspect"):
            ren[c] = "aspect"
    df = df.rename(columns=ren)[["EntryID", "term", "aspect"]]
    if experimental_only and "evidence" in (c.lower() for c in df.columns):
        df = df[df["evidence"].isin(C.EXPERIMENTAL_EVIDENCE)]
    return df


def build_vocab(terms_df, godag, aspect):
    """Most-frequent terms for an aspect (after DAG propagation of labels)."""
    sub = terms_df[terms_df["aspect"] == aspect]
    # propagate each protein's annotations before counting frequency
    counts = {}
    for pid, grp in sub.groupby("EntryID")["term"]:
        for t in godag.propagate_terms(grp):
            counts[t] = counts.get(t, 0) + 1
    ranked = sorted(counts, key=counts.get, reverse=True)
    top = C.TOP_TERMS_PER_ASPECT[aspect]
    return ranked[:top]


def build_label_matrix(terms_df, godag, aspect, vocab, protein_order):
    """[N_proteins, |vocab|] binary, DAG-propagated."""
    idx = {t: i for i, t in enumerate(vocab)}
    pidx = {p: i for i, p in enumerate(protein_order)}
    Y = np.zeros((len(protein_order), len(vocab)), dtype=np.float32)
    sub = terms_df[terms_df["aspect"] == aspect]
    for pid, grp in sub.groupby("EntryID")["term"]:
        i = pidx.get(pid)
        if i is None:
            continue
        for t in godag.propagate_terms(grp):
            j = idx.get(t)
            if j is not None:
                Y[i, j] = 1.0
    return Y


def load_taxonomy(path):
    """{protein_id: taxon_id} from a 2-column tsv (with or without header).

    encoding='latin1': some taxon-list rows contain non-UTF8 bytes.
    """
    df = pd.read_csv(path, sep="\t", header=None, dtype=str, encoding="latin1")
    if not str(df.iloc[0, 1]).strip().isdigit():   # drop a header row if present
        df = df.iloc[1:]
    return dict(zip(df.iloc[:, 0].str.strip(), df.iloc[:, 1].str.strip()))


def taxon_prior(Y, row_tax, query_tax, alpha=C.TAXON_ALPHA):
    """Species-conditioned term frequency, smoothed toward the global freq.

    Y         : [N, V] training label matrix (rows aligned to `row_tax`)
    row_tax   : taxon id per training row
    query_tax : taxon id per query protein -> returns [len(query), V]
    Unseen taxa fall back to the global frequency.
    """
    g = Y.mean(0)
    sums, cnts = {}, {}
    for i, tx in enumerate(row_tax):
        if tx not in sums:
            sums[tx] = np.zeros(Y.shape[1], np.float64)
            cnts[tx] = 0
        sums[tx] += Y[i]
        cnts[tx] += 1
    prior = {tx: (sums[tx] + alpha * g) / (cnts[tx] + alpha) for tx in sums}
    out = np.empty((len(query_tax), Y.shape[1]), np.float32)
    for r, tx in enumerate(query_tax):
        out[r] = prior.get(tx, g)
    return out


def load_ia(vocab):
    """Information-accretion weights aligned to `vocab` (1.0 if missing/no file)."""
    w = np.ones(len(vocab), dtype=np.float64)
    if not C.IA_FILE.exists():
        return w
    ia = {}
    with open(C.IA_FILE) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    ia[parts[0]] = float(parts[1])
                except ValueError:
                    continue
    for i, t in enumerate(vocab):
        if t in ia:
            w[i] = ia[t]
    return w
