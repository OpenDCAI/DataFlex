from collections import Counter

from datasets import Dataset

from dataflex.train.dataset import MixedProportionManager


def _sources(*sizes):
    return {str(i): Dataset.from_dict({"row": list(range(size))}) for i, size in enumerate(sizes)}


def test_short_snapshot_skips_disabled_domain():
    manager = MixedProportionManager(_sources(3, 3, 3, 3, 3), proportions=[0.25, 0.25, 0.25, 0.25, 0.0])

    rows = list(manager.rebuild(num_samples=3, seed=42))
    assert len(rows) == 3
    assert len({row["domain_id"] for row in rows}) == 3
    assert all(row["domain_id"] != 4 for row in rows)
    assert list(manager.rebuild(num_samples=3, seed=42)) == rows


def test_updated_mixture_uses_largest_remainder():
    manager = MixedProportionManager(_sources(1, 1, 1, 1))
    manager.set_proportions([0.45, 0.35, 0.2, 0.0])

    # Exact quotas are 3.15, 2.45, 1.40, 0. The second domain gets the extra row.
    snapshot = manager.rebuild(num_samples=7)
    assert Counter(row["domain_id"] for row in snapshot) == {0: 3, 1: 3, 2: 1}


def test_stratified_snapshot_skips_empty_domain():
    manager = MixedProportionManager(_sources(3, 2, 1, 0), sample_rule="stratified")

    snapshot = manager.rebuild(num_samples=4)
    assert Counter(row["domain_id"] for row in snapshot) == {0: 2, 1: 1, 2: 1}
