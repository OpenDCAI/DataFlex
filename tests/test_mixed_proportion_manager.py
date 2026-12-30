from collections import Counter

import pytest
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


def test_mixture_and_uniform_skip_empty_domains():
    for kwargs in (
        {"sample_rule": "mixture", "proportions": None},
        {"sample_rule": "mixture", "proportions": [0.7, 0.3]},
        {"sample_rule": "uniform"},
    ):
        manager = MixedProportionManager(_sources(3, 0), **kwargs)
        snapshot = manager.rebuild(num_samples=4, seed=42)
        assert len(snapshot) == 4
        assert all(row["domain_id"] == 0 for row in snapshot)


def test_rebuild_defaults_num_samples_to_total_source_size():
    manager = MixedProportionManager(_sources(3, 2), proportions=[0.6, 0.4])

    snapshot = manager.rebuild()
    assert Counter(row["domain_id"] for row in snapshot) == {0: 3, 1: 2}


def test_rebuild_empty_sources_edge_cases():
    manager = MixedProportionManager(_sources(0, 0), sample_rule="uniform")
    assert len(manager.rebuild(num_samples=0)) == 0
    with pytest.raises(ValueError, match="empty"):
        manager.rebuild(num_samples=2)
