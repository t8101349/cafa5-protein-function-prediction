"""Write a CAFA 5 submission TSV from per-aspect score matrices.

Submission format (tab-separated, no header):
    <ProteinID>\t<GO term>\t<confidence in (0,1]>
Capped at MAX_TERMS_PER_PROTEIN predictions per protein, scores rounded to 3dp,
zeros dropped.
"""
import numpy as np

from . import config as C


def write_submission(path, proteins, aspect_blocks, min_score=1e-3):
    """aspect_blocks: list of (vocab, score_matrix[N, |vocab|]) for each aspect.
    `proteins` indexes rows of every score_matrix (same order).
    """
    # gather all (protein, term, score) then keep top-K per protein
    n = len(proteins)
    # collect per protein into a dict of term->score taking max across aspects
    per_protein = [dict() for _ in range(n)]
    for vocab, scores in aspect_blocks:
        for j, term in enumerate(vocab):
            col = scores[:, j]
            nz = np.where(col >= min_score)[0]
            for i in nz:
                d = per_protein[i]
                s = float(col[i])
                if s > d.get(term, 0.0):
                    d[term] = s

    with open(path, "w", encoding="utf-8") as fh:
        for i, pid in enumerate(proteins):
            items = sorted(per_protein[i].items(), key=lambda kv: kv[1], reverse=True)
            items = items[: C.MAX_TERMS_PER_PROTEIN]
            for term, s in items:
                fh.write(f"{pid}\t{term}\t{round(s, 3)}\n")
    return path
