# Prediction model (ensemble)

The predictor is an **ensemble of three branches** that each output a per-term
score, blended by weight, then propagated up the GO DAG. Everything below matches
the code ([`03_train_mlp.py`](../scripts/03_train_mlp.py),
[`04_homology.py`](../scripts/04_homology.py),
[`03b_taxon_prior.py`](../scripts/03b_taxon_prior.py),
[`05_ensemble.py`](../scripts/05_ensemble.py)).

## Whole-ensemble structure

```mermaid
flowchart TB
    subgraph IN["Input: one test protein"]
        SEQ["amino-acid sequence"]
        TAXID["taxon id"]
    end

    subgraph B1["Branch 1 — ESM-2 MLP  (weight 0.62)"]
        direction TB
        SEQ --> E1["ESM-2 encoder (frozen)"] --> V1["embedding [1280]"]
        V1 --> M1["MLP 1280→1024→1024→V<br/>(one per aspect)"] --> P1["pred_mlp [V]"]
    end

    subgraph B2["Branch 2 — DIAMOND homology  (weight 0.28)"]
        direction TB
        SEQ --> D1["DIAMOND blastp<br/>vs train sequence DB"] --> D2["homolog hits + bitscore"]
        D2 --> D3["bitscore-weighted<br/>GO transfer from homologs"] --> P2["pred_homology [V]"]
    end

    subgraph B3["Branch 3 — taxon prior  (weight 0.10)"]
        direction TB
        TAXID --> T1["species GO frequency<br/>(α-smoothed → global)"] --> P3["pred_taxon [V]"]
    end

    P1 --> BL["weighted blend<br/>(0.62·mlp + 0.28·hom + 0.10·tax) / Σw"]
    P2 --> BL
    P3 --> BL
    BL --> PR["GO-DAG propagate<br/>parent ≥ child"]
    PR --> TH["min_score filter<br/>+ top-1500 / protein"]
    TH --> OUT["submission.tsv"]

    NOTE["※ run once per aspect (BPO / CCO / MFO),<br/>each with its own vocab V and MLP"]
```

Each branch is **built from the training data**:

```mermaid
flowchart LR
    subgraph TRAIN["Training data"]
        TS["train sequences"]
        TL["train GO labels<br/>(DAG-propagated)"]
        TX["train taxonomy"]
    end
    TS --> BMLP["train MLP<br/>(embeddings ⇄ labels, aligned)"]
    TL --> BMLP
    TS --> BHOM["build DIAMOND DB"]
    TL --> BHOM
    TL --> BTAX["per-species GO frequency"]
    TX --> BTAX
    BMLP -.->|pred_mlp| ENS(("ensemble"))
    BHOM -.->|pred_homology| ENS
    BTAX -.->|pred_taxon| ENS
```

- All three branches emit a **`[V]` score vector on the same GO-term axis**
  (V = terms for that aspect: BPO 1500 · CCO 800 · MFO 1000), so they add directly.
- **Blend** = elementwise weighted average; weights from `config.ENSEMBLE_WEIGHTS`,
  divided by the sum of applied weights.
- **DAG propagation is last**, guaranteeing `score(parent) ≥ score(child)`.
- The whole thing runs **3× independently** (one vocab + one MLP per aspect).

## Branch 1 detail — ESM-2 → MLP

Frozen protein language model → fixed vector → small trainable classifier.

```mermaid
flowchart TB
    SEQ["Protein sequence · L residues"]
    subgraph ESM["❄️ ESM-2 encoder — frozen, pretrained"]
        direction TB
        TOK["tokenize [L+2]"] --> ENC["ESM-2 transformer<br/>esm2_t33_650M · 33 layers"]
        ENC --> RES["per-residue [L, 1280]"] --> POOL["mask-aware mean-pool"] --> VEC["[1280]"]
    end
    SEQ --> TOK
    VEC --> NORM["L2 normalize [1280]"]
    subgraph MLP["🔥 MLP head — trainable, one per aspect"]
        direction TB
        L1["Linear 1280→1024"] --> BN1["BatchNorm"] --> R1["ReLU"] --> D1["Dropout 0.3"]
        D1 --> L2["Linear 1024→1024"] --> BN2["BatchNorm"] --> R2["ReLU"] --> D2["Dropout 0.3"]
        D2 --> L3["Linear 1024→V"] --> SIG["sigmoid"]
    end
    NORM --> L1
    SIG --> P1["pred_mlp [V] = P(term | sequence)"]
```

| Item | Value |
|------|-------|
| Encoder | `facebook/esm2_t33_650M_UR50D` (frozen, `.half()`), 1280-d |
| MLP | 1280 → 1024 → 1024 → V, BatchNorm + ReLU + Dropout(0.3) |
| Loss / opt | `BCEWithLogitsLoss` / AdamW (lr 1e-3, wd 1e-5), 20 ep, bs 256 |
| Strength | generalizes to proteins with **no** close homolog |

## Branch 2 detail — DIAMOND homology

For a test protein, align to the training set and copy homologs' GO terms,
weighted by bitscore: `score(term) = Σ bitscore·[homolog has term] / Σ bitscore`.
Extremely accurate when a close homolog exists; contributes 0 otherwise.

## Branch 3 detail — per-taxon prior

`prior(term | taxon) = (n_taxon·freq_taxon + α·freq_global) / (n_taxon + α)`,
with α = `config.TAXON_ALPHA`. Cheap, species-aware; unseen taxa fall back to the
global frequency.

## Why an ensemble

| Branch | Wins when | Blind spot |
|--------|-----------|------------|
| ESM-2 MLP | no homolog, but a learnable pattern | rare/very specific terms |
| DIAMOND homology | a close homolog exists | no homolog → 0 |
| taxon prior | strong species bias | protein-specific function |

The blind spots are complementary, so the blend beats any single branch. See
[ARCHITECTURE.md](ARCHITECTURE.md) for the full data-flow and the alignment invariant.
