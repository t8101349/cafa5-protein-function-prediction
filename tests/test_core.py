"""Unit tests for the data-free core (GO DAG + weighted F-max).

Run:  pytest    (or: python -m pytest -q)
These need neither the competition data nor a GPU.
"""
import os
import tempfile

import numpy as np
import pytest

from cafa5.godag import GODag
from cafa5.metric import weighted_fmax


MINI_OBO = """format-version: 1.2

[Term]
id: GO:0000003
namespace: biological_process

[Term]
id: GO:0000002
namespace: biological_process
is_a: GO:0000003

[Term]
id: GO:0000001
namespace: biological_process
is_a: GO:0000002

[Term]
id: GO:0009999
namespace: biological_process
is_obsolete: true
is_a: GO:0000003
"""


@pytest.fixture
def dag():
    fd, path = tempfile.mkstemp(suffix=".obo")
    with os.fdopen(fd, "w") as fh:
        fh.write(MINI_OBO)
    try:
        yield GODag(path)
    finally:
        os.unlink(path)


def test_ancestors_include_self_and_transitive(dag):
    assert dag.ancestors("GO:0000001") == {"GO:0000001", "GO:0000002", "GO:0000003"}


def test_obsolete_dropped(dag):
    assert "GO:0009999" not in dag.ns


def test_score_propagation_flows_up(dag):
    vocab = ["GO:0000001", "GO:0000002", "GO:0000003"]
    pairs = dag.build_ancestor_matrix(vocab)
    prop = GODag.propagate_scores(np.array([[0.9, 0.1, 0.0]]), pairs)
    assert np.allclose(prop[0], [0.9, 0.9, 0.9])


def test_fmax_perfect_is_one():
    y = np.array([[1, 1, 0], [0, 1, 1]], dtype=float)
    assert weighted_fmax(y, y) == pytest.approx(1.0)


def test_fmax_all_wrong_is_zero():
    y = np.array([[1, 1, 0], [0, 1, 1]], dtype=float)
    assert weighted_fmax(y, (1 - y) * 0.99) < 1e-6


def test_fmax_in_unit_range_with_ia_weights():
    y = np.array([[1, 1, 0], [0, 1, 1]], dtype=float)
    s = np.array([[0.9, 0.2, 0.0], [0.0, 0.2, 0.9]])
    f = weighted_fmax(y, s, ia=np.array([5.0, 1.0, 5.0]))
    assert 0.0 < f <= 1.0
