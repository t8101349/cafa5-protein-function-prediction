"""Blend MLP + homology (+ naive) predictions and write the final submission.

Reads any work/pred_*_<aspect>.npz produced by the earlier scripts (mlp,
homology, taxon), aligns them to a common per-aspect vocab, blends with
configurable weights, re-propagates up the DAG, and writes one submission TSV.

Run:  python -m scripts.05_ensemble --weights mlp=0.62,homology=0.28,taxon=0.10
(default weights come from config.ENSEMBLE_WEIGHTS)
"""
import sys, pathlib, argparse, glob, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from cafa5 import config as C
from cafa5.godag import GODag
from cafa5.data import load_train_terms, build_vocab, build_label_matrix, read_fasta
from cafa5.submission import write_submission


def source_of(fname):
    m = re.match(r"pred_(mlp|homology|taxon|naive)", pathlib.Path(fname).stem)
    return m.group(1) if m else "other"


def main():
    default_w = ",".join(f"{k}={v}" for k, v in C.ENSEMBLE_WEIGHTS.items())
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=default_w)
    ap.add_argument("--out", default=str(C.WORK_DIR / "submission.tsv"))
    ap.add_argument("--min-score", type=float, default=C.FINAL_MIN_SCORE)
    args = ap.parse_args()
    weights = dict(kv.split("=") for kv in args.weights.split(","))
    weights = {k: float(v) for k, v in weights.items()}

    godag = GODag(C.OBO_FILE)
    terms = load_train_terms()
    test_ids = sorted(read_fasta(C.TEST_FASTA))
    tidx = {p: i for i, p in enumerate(test_ids)}

    blocks = []
    for aspect in C.ASPECTS:
        vocab = build_vocab(terms, godag, aspect)
        vidx = {t: j for j, t in enumerate(vocab)}
        acc = np.zeros((len(test_ids), len(vocab)), dtype=np.float32)
        wsum = 0.0

        # naive frequency component (computed on the fly)
        if weights.get("naive", 0) > 0:
            Y = build_label_matrix(terms, godag, aspect, vocab, sorted(
                read_fasta(C.TRAIN_FASTA)))
            freq = Y.mean(axis=0)
            acc += weights["naive"] * np.tile(freq, (len(test_ids), 1))
            wsum += weights["naive"]

        for f in glob.glob(str(C.WORK_DIR / f"pred_*_{aspect}.npz")):
            src = source_of(f)
            w = weights.get(src, 0.0)
            if w == 0:
                continue
            d = np.load(f, allow_pickle=True)
            ids = list(d["ids"]); vsrc = list(d["vocab"]); sc = d["scores"]
            # align rows + columns to the common (test_ids, vocab)
            row = [tidx[p] for p in ids]
            col = [vidx.get(t, -1) for t in vsrc]
            keep = [k for k, c in enumerate(col) if c >= 0]
            tmp = np.zeros((len(test_ids), len(vocab)), dtype=np.float32)
            tmp[np.ix_(row, [col[k] for k in keep])] = sc[:, keep]
            acc += w * tmp
            wsum += w
            print(f"[{aspect}] + {pathlib.Path(f).name} (w={w})")

        if wsum > 0:
            acc /= wsum
        pairs = godag.build_ancestor_matrix(vocab)
        acc = GODag.propagate_scores(acc, pairs)
        blocks.append((vocab, acc))

    write_submission(args.out, test_ids, blocks, min_score=args.min_score)
    print("\nwrote", args.out)
    print("format check (3 tab cols, no surrounding quotes):")
    with open(args.out) as fh:
        for _ in range(3):
            print(" ", repr(fh.readline().rstrip("\n")))


if __name__ == "__main__":
    main()
