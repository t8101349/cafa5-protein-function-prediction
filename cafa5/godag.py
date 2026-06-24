"""GO DAG: ancestor lookup + true-path propagation.

The GO "true-path rule": if a protein is annotated with a term, it is implicitly
annotated with every ancestor of that term. We must propagate this for both the
training labels and the final predictions, otherwise the metric (which scores
against the propagated ground truth) is miscalibrated.
"""
import numpy as np
from functools import lru_cache

from .obo import parse_obo


class GODag:
    def __init__(self, obo_path):
        self.ns, self.parents = parse_obo(obo_path)
        self._anc_cache = {}

    def ancestors(self, term):
        """All ancestors of `term`, INCLUDING the term itself."""
        if term in self._anc_cache:
            return self._anc_cache[term]
        seen, stack = set(), [term]
        while stack:
            t = stack.pop()
            if t in seen:
                continue
            seen.add(t)
            stack.extend(self.parents.get(t, ()))
        self._anc_cache[term] = seen
        return seen

    def propagate_terms(self, terms):
        """Expand a set/iterable of terms to include all ancestors."""
        out = set()
        for t in terms:
            out |= self.ancestors(t)
        return out

    # ---- vectorized score propagation over a fixed vocabulary ----
    def build_ancestor_matrix(self, vocab):
        """For a term vocabulary (list), build the list of (child_idx, ancestor_idx)
        pairs restricted to ancestors that are themselves in the vocabulary.
        Used to propagate a [N, |vocab|] score matrix.
        """
        idx = {t: i for i, t in enumerate(vocab)}
        pairs = []
        for t, ci in idx.items():
            for a in self.ancestors(t):
                ai = idx.get(a)
                if ai is not None:
                    pairs.append((ci, ai))
        pairs = np.asarray(pairs, dtype=np.int64)
        return pairs  # shape [P, 2]: column 0 = source term, column 1 = ancestor

    @staticmethod
    def propagate_scores(scores, pairs):
        """In-place upward max-propagation of a [N, V] score matrix.

        For every (child c, ancestor a) pair, ancestor score = max(anc, child).
        Guarantees score(parent) >= score(child), as CAFA expects.
        """
        # group by ancestor and take elementwise max of all its descendants
        out = scores.copy()
        c = pairs[:, 0]
        a = pairs[:, 1]
        # np.maximum.at scatters with max reduction
        np.maximum.at(out, (slice(None), a), scores[:, c])
        return out
