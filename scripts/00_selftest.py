"""Synthetic self-test for the parts that don't need the real data or a GPU.

Verifies:
  1. GO DAG ancestor lookup + true-path propagation of labels
  2. vectorized upward score propagation (parent >= child)
  3. weighted F-max edges: perfect prediction -> 1.0, IA weighting behaves

Run:  python -m scripts.00_selftest
"""
import sys, pathlib, tempfile, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from cafa5.obo import parse_obo
from cafa5.godag import GODag
from cafa5.metric import weighted_fmax


MINI_OBO = """format-version: 1.2

[Term]
id: GO:0000003
name: root
namespace: biological_process

[Term]
id: GO:0000002
name: mid
namespace: biological_process
is_a: GO:0000003

[Term]
id: GO:0000001
name: leaf
namespace: biological_process
is_a: GO:0000002

[Term]
id: GO:0009999
name: obsolete_thing
namespace: biological_process
is_obsolete: true
is_a: GO:0000003
"""


def test_dag():
    with tempfile.NamedTemporaryFile("w", suffix=".obo", delete=False) as fh:
        fh.write(MINI_OBO)
        path = fh.name
    try:
        dag = GODag(path)
        assert dag.ancestors("GO:0000001") == {"GO:0000001", "GO:0000002", "GO:0000003"}
        assert dag.propagate_terms({"GO:0000001"}) == {"GO:0000001", "GO:0000002", "GO:0000003"}
        assert "GO:0009999" not in dag.ns, "obsolete term must be dropped"

        vocab = ["GO:0000001", "GO:0000002", "GO:0000003"]
        pairs = dag.build_ancestor_matrix(vocab)
        scores = np.array([[0.9, 0.1, 0.0]])     # high on leaf only
        prop = GODag.propagate_scores(scores, pairs)
        # leaf score must flow up to mid and root
        assert np.allclose(prop[0], [0.9, 0.9, 0.9]), prop
    finally:
        os.unlink(path)
    print("DAG ........... OK")


def test_metric():
    y_true = np.array([[1, 1, 0], [0, 1, 1]], dtype=float)
    # perfect, confident prediction
    assert abs(weighted_fmax(y_true, y_true) - 1.0) < 1e-9

    # all-wrong prediction -> 0
    y_bad = 1 - y_true
    assert weighted_fmax(y_true, y_bad * 0.99) < 1e-6

    # IA weighting: up-weighting a correctly-hit term keeps Fmax high
    y_score = np.array([[0.9, 0.2, 0.0], [0.0, 0.2, 0.9]])
    f_plain = weighted_fmax(y_true, y_score)
    f_weighted = weighted_fmax(y_true, y_score, ia=np.array([5.0, 1.0, 5.0]))
    assert 0.0 < f_plain <= 1.0 and 0.0 < f_weighted <= 1.0
    print("metric ........ OK")


if __name__ == "__main__":
    test_dag()
    test_metric()
    print("\nall self-tests passed")
