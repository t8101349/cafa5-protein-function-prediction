"""Homology-based label transfer with DIAMOND (BLASTp-style).

Idea: align each test protein to the training proteins; transfer the GO terms of
the hits, weighted by bitscore. This complements the PLM-MLP — it shines exactly
where embeddings are weak (specific functions seen in close homologs).

Requires the `diamond` binary (conda install -c bioconda diamond, or the Kaggle
apt package). Steps:
    1. write train/test FASTA (already provided by the competition)
    2. diamond makedb --in train.fasta -d traindb
    3. diamond blastp -q test.fasta -d traindb -o hits.tsv \
         --outfmt 6 qseqid sseqid bitscore --max-target-seqs 250 --evalue 0.001
    4. python -m scripts.04_homology --hits hits.tsv

Outputs work/pred_homology_<aspect>.npz aligned to the same per-aspect vocab.
"""
import sys, pathlib, argparse, subprocess, shutil
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from cafa5 import config as C
from cafa5.godag import GODag
from cafa5.data import read_fasta, load_train_terms, build_vocab


def run_diamond(train_fasta, test_fasta, out_hits, threads=4):
    if shutil.which("diamond") is None:
        raise RuntimeError("diamond not on PATH; install it or run the steps manually")
    db = C.WORK_DIR / "traindb"
    subprocess.run(["diamond", "makedb", "--in", str(train_fasta),
                    "-d", str(db)], check=True)
    subprocess.run(["diamond", "blastp", "-q", str(test_fasta), "-d", str(db),
                    "-o", str(out_hits), "--outfmt", "6", "qseqid", "sseqid",
                    "bitscore", "--max-target-seqs", "250", "--evalue", "0.001",
                    "-p", str(threads)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", default=None,
                    help="precomputed diamond outfmt-6 (qseqid sseqid bitscore). "
                         "If omitted, diamond is run for you.")
    args = ap.parse_args()

    hits_path = pathlib.Path(args.hits) if args.hits else (C.WORK_DIR / "hits.tsv")
    if args.hits is None:
        run_diamond(C.TRAIN_FASTA, C.TEST_FASTA, hits_path)

    hits = pd.read_csv(hits_path, sep="\t", header=None,
                       names=["q", "s", "bit"])
    godag = GODag(C.OBO_FILE)
    terms = load_train_terms()
    test_ids = sorted(read_fasta(C.TEST_FASTA))
    tidx = {p: i for i, p in enumerate(test_ids)}

    # train protein -> propagated term set, per aspect computed lazily below
    for aspect in C.ASPECTS:
        vocab = build_vocab(terms, godag, aspect)
        vidx = {t: j for j, t in enumerate(vocab)}
        sub = terms[terms["aspect"] == aspect]
        prot_terms = {}
        for pid, grp in sub.groupby("EntryID")["term"]:
            prot_terms[pid] = [vidx[t] for t in godag.propagate_terms(grp)
                               if t in vidx]

        scores = np.zeros((len(test_ids), len(vocab)), dtype=np.float32)
        norm = np.zeros(len(test_ids), dtype=np.float32)
        for q, s, bit in hits.itertuples(index=False):
            i = tidx.get(q)
            cols = prot_terms.get(s)
            if i is None or not cols:
                continue
            scores[i, cols] += bit       # bitscore-weighted vote
            norm[i] += bit
        norm[norm == 0] = 1.0
        scores /= norm[:, None]          # normalise to (0,1] confidence

        np.savez_compressed(
            C.WORK_DIR / f"pred_homology_{aspect}.npz",
            ids=np.array(test_ids), vocab=np.array(vocab), scores=scores)
        print(f"[{aspect}] homology predictions written ({scores.shape})")


if __name__ == "__main__":
    main()
