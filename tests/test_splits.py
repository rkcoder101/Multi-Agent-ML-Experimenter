"""Split disjointness, stratification, determinism and holdout sealing."""

import numpy as np
import pytest

from conftest import simple_frame, spec_for
from experimentlab.data.loader import normalize_frame
from experimentlab.data.splits import encode_target, make_split_plan, seal
from experimentlab.finalize import HoldoutSealedError

FP = "f" * 64


def _plan(frame, seed=0, fp=FP):
    return make_split_plan(frame, spec_for(), fp, seed=seed, holdout_fraction=0.2, n_folds=3)


@pytest.fixture
def frame():
    return normalize_frame(simple_frame(300))


def test_holdout_and_dev_are_disjoint_and_complete(frame):
    plan = _plan(frame)
    dev, hold = set(plan.dev_rows), set(plan.holdout_rows)
    assert dev.isdisjoint(hold)
    assert dev | hold == set(frame.index)
    assert len(hold) == 60  # 20% of 300


def test_folds_are_disjoint_partition_of_dev_only(frame):
    plan = _plan(frame)
    dev, hold = set(plan.dev_rows), set(plan.holdout_rows)
    val_union = set()
    for f in plan.folds:
        tr, va = set(f.train_rows), set(f.val_rows)
        assert tr.isdisjoint(va)
        assert tr | va == dev
        assert (tr | va).isdisjoint(hold)
        assert val_union.isdisjoint(va)  # each dev row validates exactly once
        val_union |= va
    assert val_union == dev


def test_stratification(frame):
    plan = _plan(frame)
    y, _ = encode_target(frame, spec_for())
    overall = y.mean()
    ys = dict(zip(frame.index, y, strict=True))
    for rows in [plan.holdout_rows, *[f.val_rows for f in plan.folds]]:
        share = np.mean([ys[r] for r in rows])
        assert abs(share - overall) < 0.03


def test_deterministic_and_seed_sensitive(frame):
    a, b = _plan(frame, seed=7), _plan(frame, seed=7)
    assert a == b and a.split_id == b.split_id
    assert _plan(frame, seed=8).split_id != a.split_id
    assert _plan(frame, seed=7, fp="e" * 64).split_id != a.split_id  # tied to the dataset


def test_seal_gives_dev_rows_only_and_blocks_holdout(frame):
    spec = spec_for()
    plan = _plan(frame)
    dev, vault = seal(frame, spec, plan)
    assert tuple(dev.X.index) == plan.dev_rows
    assert "y" not in dev.X.columns
    assert vault.holdout_row_numbers == plan.holdout_rows
    assert set(dev.X.index).isdisjoint(vault.holdout_row_numbers)
    for _tr, va in dev.folds:  # positions map back to the plan's row numbers
        assert set(dev.X.index[va]) <= set(plan.dev_rows)
    with pytest.raises(HoldoutSealedError):
        vault.score(object())
    assert vault.denied_requests == 1 and vault.scores_computed == 0
