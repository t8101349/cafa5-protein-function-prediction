# Architecture

## Pipeline overview

```mermaid
flowchart TB
    subgraph IN["Competition data (/kaggle/input/.../)"]
        FA["train_sequences.fasta"]
        TT["train_terms.tsv"]
        OBO["go-basic.obo"]
        TX["train_taxonomy.tsv"]
        TEFA["testsuperset.fasta"]
        TETX["testsuperset-taxon-list.tsv"]
        IA["IA.txt"]
    end

    OBO --> DAG["GO DAG<br/>ancestors + true-path propagation"]
    TT --> LM["per-aspect label matrix<br/>(DAG-propagated)"]
    DAG --> LM

    subgraph SRC["Prediction sources — per aspect: BPO / CCO / MFO"]
        FA --> EMB["ESM-2 embeddings<br/>mean-pooled, saved with ids"]
        TEFA --> EMB
        EMB -->|"load_aligned: reorder by id"| MLP["MLP<br/>pred_mlp"]
        LM --> MLP

        FA --> DMD["DIAMOND blastp"]
        TEFA --> DMD
        DMD --> HOM["homology label transfer<br/>bitscore-weighted → pred_homology"]
        LM --> HOM

        TX --> TAX["per-taxon prior<br/>species freq, α-smoothed → pred_taxon"]
        TETX --> TAX
        LM --> TAX
    end

    MLP --> ENS["weighted blend<br/>mlp .62 · homology .28 · taxon .10"]
    HOM --> ENS
    TAX --> ENS
    ENS --> PROP["DAG propagate scores<br/>(parent ≥ child)"]
    PROP --> SUB["submission.tsv<br/>tab-sep · no header · GO: prefix"]

    LM --> CV["weighted F-max (CV)"]
    IA --> CV
    MLP -.eval.-> CV
    TAX -.eval.-> CV
```

## Why each piece

| Stage | Role | Notes |
|-------|------|-------|
| **GO DAG** | ancestors + true-path propagation | applied to *labels* and *predictions*; `score(parent) ≥ score(child)` |
| **Label matrix** | `[N proteins, V terms]` per aspect | vocab = top-N most frequent propagated terms |
| **ESM-2 → MLP** | main signal | mean-pooled embeddings → 2-layer MLP; **must realign embeddings to label order by id** |
| **DIAMOND homology** | complements the MLP | transfers homolog GO terms, bitscore-weighted |
| **Per-taxon prior** | cheap boost | species-conditioned frequency, backoff to global |
| **Ensemble** | weighted blend + re-propagate | weights tuned on CV |
| **Weighted F-max** | offline CV | information-accretion weighted; the official CAFA metric |

## The alignment invariant (the bug that scored 0.013)

Embeddings are written in **FASTA order**, but labels and the submission use
**sorted** protein ids. Row `i` of every matrix must refer to the *same* protein:

```
Xtr[i]  ⇄  train_ids[i]  ⇄  Y[i]          (train: features ⇄ labels)
Xte[i]  ⇄  test_ids[i]   ⇄  submission row i
```

`load_aligned(path, order)` enforces this by reordering the embedding matrix via
the `ids` array saved alongside it. Skipping it trains the MLP on mismatched
(feature, label) pairs → predictions are near-random → leaderboard ≈ 0.01.

## Kaggle execution (two-notebook split)

The ESM-2 pass over ~140k sequences takes hours, so it is split so the expensive
embeddings are computed once and reused:

```mermaid
flowchart LR
    subgraph N1["Notebook 1 — produce embeddings (GPU)"]
        A1["CELL 1-3b: DAG, naive, taxon"] --> A2["CELL 4: ESM-2 → emb_*.npz"]
    end
    A2 -->|"add as dataset / notebook output"| B1
    subgraph N2["Notebook 2 — train + ensemble (GPU, minutes)"]
        B1["load_aligned(emb_*.npz)"] --> B2["CELL 5: MLP"]
        B2 --> B3["CELL 6: DIAMOND"]
        B3 --> B4["CELL 7: ensemble → submission.tsv"]
    end
```

The single-file [`kaggle/kaggle_cafa5.py`](../kaggle/kaggle_cafa5.py) runs all
cells in one session (embeddings included); the two-notebook split above is the
same code with CELL 4's output persisted between notebooks.
```
