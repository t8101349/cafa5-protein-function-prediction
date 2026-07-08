"""Per-taxon (species-conditioned) naive prior.

Term frequency computed within each species, smoothed toward the global
frequency (backoff strength config.TAXON_ALPHA). Beats the plain global naive
because many GO terms are strongly species-biased. Cheap, CPU-only.

Outputs work/pred_taxon_<aspect>.npz for the ensemble, and prints per-aspect CV
(taxon-prior vs global-naive).

Run:  python -m scripts.03b_taxon_prior
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.model_selection import train_test_split

from cafa5 import config as C
from cafa5.godag import GODag
from cafa5.data import (read_fasta, load_train_terms, build_vocab,
                        build_label_matrix, load_ia, load_taxonomy, taxon_prior)
from cafa5.metric import weighted_fmax


def main():
    godag = GODag(C.OBO_FILE)
    terms = load_train_terms()
    train_ids = sorted(read_fasta(C.TRAIN_FASTA))
    test_ids = sorted(read_fasta(C.TEST_FASTA))

    train_tax = load_taxonomy(C.TRAIN_TAX)
    test_tax = load_taxonomy(C.TEST_TAX)
    print(f"taxa: train={len(set(train_tax.values()))} test={len(set(test_tax.values()))}")

    row_tax = [train_tax.get(p, "NA") for p in train_ids]
    q_tax = [test_tax.get(p, "NA") for p in test_ids]

    for aspect in C.ASPECTS:
        vocab = build_vocab(terms, godag, aspect)
        ia = load_ia(vocab)
        Y = build_label_matrix(terms, godag, aspect, vocab, train_ids)

        tr, va = train_test_split(np.arange(len(train_ids)), test_size=0.1,
                                  random_state=C.SEED)
        pva = taxon_prior(Y[tr], [row_tax[i] for i in tr], [row_tax[i] for i in va])
        f_tax = weighted_fmax(Y[va], pva, ia)
        f_glob = weighted_fmax(Y[va], np.tile(Y[tr].mean(0), (len(va), 1)), ia)
        print(f"[{aspect}] Fmax taxon-prior={f_tax:.4f}  vs global-naive={f_glob:.4f}")

        pte = taxon_prior(Y, row_tax, q_tax)
        np.savez_compressed(
            C.WORK_DIR / f"pred_taxon_{aspect}.npz",
            ids=np.array(test_ids), vocab=np.array(vocab), scores=pte.astype(np.float32))


if __name__ == "__main__":
    main()
