"""Tiny go-basic.obo parser (no external deps).

We only need: term id, namespace, and the is_a / part_of relationships used to
walk the GO DAG. Obsolete terms are skipped.
"""
from collections import defaultdict


def parse_obo(path):
    """Return (ns, parents) where
        ns[term]      = 'biological_process' | 'cellular_component' | 'molecular_function'
        parents[term] = set of direct parent terms (is_a + part_of)
    """
    ns = {}
    parents = defaultdict(set)
    cur, cur_ns, cur_parents, obsolete = None, None, set(), False

    def flush():
        if cur and not obsolete:
            if cur_ns:
                ns[cur] = cur_ns
            parents[cur] |= cur_parents

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line == "[Term]":
                flush()
                cur, cur_ns, cur_parents, obsolete = None, None, set(), False
            elif line.startswith("[") and line.endswith("]"):
                # some other stanza (e.g. [Typedef]) -> stop collecting
                flush()
                cur, cur_ns, cur_parents, obsolete = None, None, set(), False
            elif line.startswith("id: GO:"):
                cur = line[len("id: "):].strip()
            elif line.startswith("namespace: "):
                cur_ns = line[len("namespace: "):].strip()
            elif line.startswith("is_obsolete: true"):
                obsolete = True
            elif line.startswith("is_a: GO:"):
                cur_parents.add(line.split()[1].strip())
            elif line.startswith("relationship: part_of GO:"):
                cur_parents.add(line.split()[2].strip())
        flush()

    return dict(ns), {k: v for k, v in parents.items()}
