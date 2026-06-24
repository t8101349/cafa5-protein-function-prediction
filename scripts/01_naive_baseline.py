"""Naive frequency baseline + local CV with weighted F-max.

For every protein, predict every term with confidence = its training frequency.
This is the canonical CAFA sanity baseline: it verifies the whole plumbing
(loading -> DAG propagation -> metric -> submission) before any model.

Run:
    python -m scripts.01_naive_baseline
(requires the real CAFA data under CAFA_DATA; see cafa5/config.py)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.model_selection import train_test_split

from cafa5 import config as C
from cafa5.godag import GODag
from cafa5.data import (read_fasta, load_train_terms, build_vocab,
                        build_label_matrix, load_ia)
from cafa5.metric import weighted_fmax
from cafa5.submission import write_submission


def main():
    print("loading GO DAG ...")
    godag = GODag(C.OBO_FILE)
    print("loading sequences + terms ...")
    train_seqs = read_fasta(C.TRAIN_FASTA)
    terms = load_train_terms()
    proteins = sorted(train_seqs)

    test_seqs = read_fasta(C.TEST_FASTA) if C.TEST_FASTA.exists() else {}
    test_proteins = sorted(test_seqs)

    test_blocks, cv_scores = [], {}
    for aspect in C.ASPECTS:
        vocab = build_vocab(terms, godag, aspect)
        ia = load_ia(vocab)
        Y = build_label_matrix(terms, godag, aspect, vocab, proteins)

        # ---- local CV ----
        tr, va = train_test_split(np.arange(len(proteins)), test_size=0.1,
                                  random_state=C.SEED)
        freq = Y[tr].mean(axis=0)                       # [V] training frequency
        scores_va = np.tile(freq, (len(va), 1))         # same prediction for all
        f = weighted_fmax(Y[va], scores_va, ia)
        cv_scores[aspect] = f
        print(f"[{aspect}] vocab={len(vocab):5d}  weighted Fmax={f:.4f}")

        # ---- predictions for the test set ----
        if test_proteins:
            full_freq = Y.mean(axis=0)
            test_blocks.append((vocab, np.tile(full_freq, (len(test_proteins), 1))))

    print(f"\nmean CV weighted Fmax = {np.mean(list(cv_scores.values())):.4f}")

    if test_proteins:
        out = C.WORK_DIR / "submission_naive.tsv"
        write_submission(out, test_proteins, test_blocks)
        print("wrote", out)


if __name__ == "__main__":
    main()
