"""Extract mean-pooled protein embeddings with ESM-2 and/or ProtT5.

GPU strongly recommended. On Kaggle: add the competition dataset, enable GPU,
`pip install transformers sentencepiece`, then run for each split:

    python -m scripts.02_embed --model esm2 --split train
    python -m scripts.02_embed --model esm2 --split test
    python -m scripts.02_embed --model t5   --split train
    python -m scripts.02_embed --model t5   --split test

Outputs work/emb_<model>_<split>.npz  with arrays  ids[str], X[float32 N x D].
"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from cafa5 import config as C
from cafa5.data import read_fasta

MODELS = {
    "esm2": "facebook/esm2_t33_650M_UR50D",        # bump to t36_3B if VRAM allows
    "t5":   "Rostlab/prot_t5_xl_half_uniref50-enc",
}


def batched(items, n):
    for i in range(0, len(items), n):
        yield items[i:i + n]


@torch.no_grad()
def embed_esm(seqs, model_name, batch_size=8, max_len=1022, device="cuda"):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval().half()
    ids = list(seqs)
    out = []
    for chunk in batched(ids, batch_size):
        batch = [seqs[i][:max_len] for i in chunk]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(device)
        rep = model(**enc).last_hidden_state            # [B, L, D]
        mask = enc["attention_mask"].unsqueeze(-1)
        pooled = (rep * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(pooled.float().cpu().numpy())
        print(f"  {len(out)*batch_size}/{len(ids)}", end="\r")
    return ids, np.concatenate(out, axis=0)


@torch.no_grad()
def embed_t5(seqs, model_name, batch_size=4, max_len=1000, device="cuda"):
    from transformers import T5EncoderModel, T5Tokenizer
    tok = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_name).to(device).eval().half()
    ids = list(seqs)
    out = []
    for chunk in batched(ids, batch_size):
        # ProtT5 expects space-separated residues and rare AAs mapped to X
        batch = [" ".join(list(seqs[i][:max_len].replace("U", "X")
                                .replace("Z", "X").replace("O", "X"))) for i in chunk]
        enc = tok(batch, return_tensors="pt", padding=True,
                  add_special_tokens=True).to(device)
        rep = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        pooled = (rep * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(pooled.float().cpu().numpy())
        print(f"  {len(out)*batch_size}/{len(ids)}", end="\r")
    return ids, np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU; this will be very slow for the full set.")

    fasta = C.TRAIN_FASTA if args.split == "train" else C.TEST_FASTA
    seqs = read_fasta(fasta)
    print(f"{args.model} on {len(seqs)} {args.split} sequences ({device})")

    if args.model == "esm2":
        bs = args.batch_size or 8
        ids, X = embed_esm(seqs, MODELS["esm2"], batch_size=bs, device=device)
    else:
        bs = args.batch_size or 4
        ids, X = embed_t5(seqs, MODELS["t5"], batch_size=bs, device=device)

    out = C.WORK_DIR / f"emb_{args.model}_{args.split}.npz"
    np.savez_compressed(out, ids=np.array(ids), X=X.astype(np.float32))
    print(f"\nsaved {out}  shape={X.shape}")


if __name__ == "__main__":
    main()
