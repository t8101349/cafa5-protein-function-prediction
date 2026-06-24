# CAFA 5 — Protein Function Prediction

Predict Gene Ontology (GO) terms for proteins from sequence, for the
[CAFA 5 Kaggle competition](https://www.kaggle.com/competitions/cafa-5-protein-function-prediction).

**Approach** (the CAFA 5 leaderboard consensus):

```
final = blend( PLM-MLP  +  homology label-transfer  +  per-taxon prior )
        → propagate up the GO DAG → scored per aspect (BPO / CCO / MFO)
```

- **PLM embeddings → MLP** — ESM-2 / ProtT5 mean-pooled embeddings into a small
  per-aspect MLP. The main signal.
- **Homology label transfer** — DIAMOND BLASTp; transfer GO terms from close
  homologs, weighted by bitscore. Cheap, high return; covers what the MLP misses.
- **Per-taxon naive prior** — species-conditioned term frequency, smoothed toward
  the global frequency. A small but near-free boost.
- **GO DAG propagation** — the true-path rule, applied to both training labels and
  predictions (`score(parent) ≥ score(child)`). Mandatory for a calibrated metric.
- **Metric** — information-accretion-weighted **F-max**, the official CAFA score,
  implemented for local CV.

> Folding models (CHAI-1 / Boltz-2) are intentionally **not** used: huge compute,
> no demonstrated F-max gain here. The high-return second signal is homology.

## Layout

```
cafa5/                core library — pure numpy/pandas, runs on CPU
  config.py           paths + hyper-params (override with $CAFA_DATA)
  obo.py              minimal go-basic.obo parser
  godag.py            ancestor lookup + true-path / score propagation
  metric.py           CAFA weighted F-max
  data.py             fasta / terms loading, vocab, label matrix, IA weights
  submission.py       write the Kaggle TSV
scripts/              runnable pipeline stages (see "Run order")
  00_selftest.py      synthetic check of DAG + metric        (no data/GPU)
  01_naive_baseline.py
  02_embed.py         ESM-2 / ProtT5 embeddings              (GPU)
  03_train_mlp.py     per-aspect MLP
  04_homology.py      DIAMOND label transfer
  05_ensemble.py      blend + propagate + final submission
  build_kaggle_notebook.py   regenerate the Kaggle .ipynb from the .py
kaggle/               self-contained, single-file version for Kaggle
  kaggle_cafa5.py     source of truth (cells split on `# %%`)
  kaggle_cafa5.ipynb  generated; "Import Notebook" on Kaggle and run top-to-bottom
tests/                pytest unit tests for the data-free core
```

Two ways to use this repo:

1. **Modular** (`cafa5/` + `scripts/`) — for local dev, version control, reuse.
2. **Kaggle single-file** (`kaggle/kaggle_cafa5.ipynb`) — drop into a Kaggle GPU
   notebook, no install of this package needed.

## Quickstart (local / modular)

```bash
pip install -e .                 # core deps (numpy/pandas/scikit-learn)
pip install torch transformers sentencepiece   # only for the embedding step
export CAFA_DATA=/path/to/cafa-5-protein-function-prediction

pytest                           # verify the core (no data needed)
python -m scripts.01_naive_baseline             # baseline submission + CV number
python -m scripts.02_embed --model esm2 --split train
python -m scripts.02_embed --model esm2 --split test
python -m scripts.03_train_mlp --model esm2     # add ,t5 once you also embed t5
python -m scripts.04_homology                   # needs the `diamond` binary
python -m scripts.05_ensemble --weights mlp=0.6,homology=0.35,naive=0.05
```

## Quickstart (Kaggle)

1. New Notebook → **File → Import Notebook** → upload `kaggle/kaggle_cafa5.ipynb`.
2. Settings: **Accelerator = GPU**, **Internet = ON** (to fetch ESM-2 weights),
   then **Add Input** → the competition dataset.
3. If your mount path differs, edit the `DATA = ...` line in cell 1
   (it prints `data exists: True/False` to confirm).
4. Run cells top-to-bottom. Output: `/kaggle/working/submission.tsv`.

| Cell | Stage | Compute | Output |
|------|-------|---------|--------|
| 1–2  | DAG, metric, data loading | CPU | — |
| 3    | naive baseline + CV | CPU | `submission_naive.tsv` |
| 3b   | per-taxon prior + CV | CPU | — |
| 4    | ESM-2 embeddings | **GPU, hours** | `emb_*.npz` |
| 5    | per-aspect MLP | GPU | `submission_mlp.tsv` |
| 6    | DIAMOND homology (optional) | CPU | — |
| 7    | ensemble | CPU | **`submission.tsv`** |

## Tuning levers (rough order of payoff)

1. Bigger embedding model: `esm2_t33_650M` → `esm2_t36_3B`.
2. Add ProtT5 and concatenate (`--model esm2,t5`).
3. Ensemble weights — tune on CV, optionally per aspect.
4. MLP width/epochs; `TOP_TERMS_PER_ASPECT`.
5. Per-taxon prior strength (`ALPHA`).

## Notes

- CAFA 5 is a **file-submission** competition, so Internet may stay ON — no offline
  model constraints.
- The full ESM-2 pass over ~140k sequences takes hours even on GPU. Prototype on a
  subset first.

## License

MIT — see [LICENSE](LICENSE).
