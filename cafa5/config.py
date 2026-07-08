"""Central paths & hyper-parameters for the CAFA 5 pipeline.

Override the data directory with the env var CAFA_DATA, e.g. on Kaggle:
    export CAFA_DATA=/kaggle/input/cafa-5-protein-function-prediction
Default assumes you unzipped the competition data next to this repo.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Where the raw competition files live (Train/, Test (Targets)/, IA.txt ...)
DATA_DIR = Path(os.environ.get("CAFA_DATA", ROOT / "data"))

# Where we write intermediate artifacts (embeddings, label matrices, models...)
WORK_DIR = Path(os.environ.get("CAFA_WORK", ROOT / "work"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

# ---- raw files (CAFA 5 layout) ----
TRAIN_FASTA   = DATA_DIR / "Train" / "train_sequences.fasta"
TRAIN_TERMS   = DATA_DIR / "Train" / "train_terms.tsv"
OBO_FILE      = DATA_DIR / "Train" / "go-basic.obo"
TRAIN_TAX     = DATA_DIR / "Train" / "train_taxonomy.tsv"
TEST_FASTA    = DATA_DIR / "Test (Targets)" / "testsuperset.fasta"
TEST_TAX      = DATA_DIR / "Test (Targets)" / "testsuperset-taxon-list.tsv"
IA_FILE       = DATA_DIR / "IA.txt"

# ---- the three GO sub-ontologies ----
ASPECTS = ["BPO", "CCO", "MFO"]

# namespace string in the .obo file -> aspect code in train_terms.tsv
NS2ASPECT = {
    "biological_process": "BPO",
    "cellular_component": "CCO",
    "molecular_function": "MFO",
}

# ---- modelling knobs ----
# keep only the N most frequent terms per aspect as MLP outputs (rare terms
# can't be learned and only add noise; homology/naive still cover the tail).
TOP_TERMS_PER_ASPECT = {"BPO": 1500, "CCO": 800, "MFO": 1000}

# only experimental evidence is trustworthy for training labels
EXPERIMENTAL_EVIDENCE = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"}

# per-taxon prior: backoff strength toward the global frequency
TAXON_ALPHA = 50.0

# default ensemble weights (source -> weight); tune on CV
ENSEMBLE_WEIGHTS = {"mlp": 0.62, "homology": 0.28, "taxon": 0.10}

MAX_TERMS_PER_PROTEIN = 1500   # Kaggle submission cap
FINAL_MIN_SCORE = 0.01         # drop scores below this in the final submission
SEED = 42
