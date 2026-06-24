"""Train one MLP per GO aspect on precomputed embeddings.

Inputs : work/emb_<model>_train.npz, work/emb_<model>_test.npz  (from 02_embed)
Outputs: work/pred_mlp_<model>_<aspect>.npz  (ids, vocab, scores) for the test set
         + prints per-aspect CV weighted F-max

Run:  python -m scripts.03_train_mlp --model esm2
You can concat multiple models' embeddings with --model esm2,t5.
"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from cafa5 import config as C
from cafa5.godag import GODag
from cafa5.data import load_train_terms, build_vocab, build_label_matrix, load_ia
from cafa5.metric import weighted_fmax


def load_emb(models, split):
    """Concatenate (L2-normalized) embeddings from one or more models by id."""
    mats, ids_ref = [], None
    for m in models:
        d = np.load(C.WORK_DIR / f"emb_{m}_{split}.npz", allow_pickle=True)
        ids = list(d["ids"])
        X = d["X"].astype(np.float32)
        X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        order = {p: i for i, p in enumerate(ids)}
        if ids_ref is None:
            ids_ref = ids
        X = X[[order[p] for p in ids_ref]]      # align to first model's id order
        mats.append(X)
    return ids_ref, np.concatenate(mats, axis=1)


class MLP(nn.Module):
    def __init__(self, d_in, d_out, hidden=1024, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x):
        return self.net(x)


def train_one(Xtr, Ytr, Xva, d_out, device, epochs=20, bs=256, lr=1e-3):
    model = MLP(Xtr.shape[1], d_out).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    Xtr_t = torch.tensor(Xtr, device=device)
    Ytr_t = torch.tensor(Ytr, device=device)
    n = len(Xtr_t)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[idx]), Ytr_t[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(Xva, device=device))).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esm2", help="comma-separated, e.g. esm2,t5")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    models = args.model.split(",")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    godag = GODag(C.OBO_FILE)
    terms = load_train_terms()

    train_ids, Xtr_all = load_emb(models, "train")
    test_ids, Xte_all = load_emb(models, "test")

    for aspect in C.ASPECTS:
        vocab = build_vocab(terms, godag, aspect)
        ia = load_ia(vocab)
        Y = build_label_matrix(terms, godag, aspect, vocab, train_ids)

        tr, va = train_test_split(np.arange(len(train_ids)), test_size=0.1,
                                  random_state=C.SEED)
        pva = train_one(Xtr_all[tr], Y[tr], Xtr_all[va], len(vocab), device,
                        epochs=args.epochs)
        # propagate predicted scores up the DAG before scoring
        pairs = godag.build_ancestor_matrix(vocab)
        pva = GODag.propagate_scores(pva, pairs)
        f = weighted_fmax(Y[va], pva, ia)
        print(f"[{aspect}] {'+'.join(models)}  Fmax={f:.4f}  (vocab {len(vocab)})")

        # retrain on all data, predict test
        pte = train_one(Xtr_all, Y, Xte_all, len(vocab), device, epochs=args.epochs)
        pte = GODag.propagate_scores(pte, pairs)
        np.savez_compressed(
            C.WORK_DIR / f"pred_mlp_{'_'.join(models)}_{aspect}.npz",
            ids=np.array(test_ids), vocab=np.array(vocab), scores=pte.astype(np.float32))


if __name__ == "__main__":
    main()
