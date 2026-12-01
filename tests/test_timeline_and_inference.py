import numpy as np
import pytest

from mortgage_cr import inference as inf
from mortgage_cr.timeline import ADJACENT, CLEAN, IN_TIME, clean_test_months, label_triple

# Direction and label of every (block, window) pair at H = 12, as reported in the results chapter.
REPORTED_H12 = {
    ("E1", "W1"): ("forward", ADJACENT), ("E1", "W2"): ("overlap", IN_TIME),
    ("E1", "W3"): ("backward", CLEAN), ("E1", "W4"): ("backward", CLEAN),
    ("E2", "W1"): ("forward", CLEAN), ("E2", "W2"): ("forward", ADJACENT),
    ("E2", "W3"): ("backward", ADJACENT), ("E2", "W4"): ("backward", CLEAN),
    ("E3", "W1"): ("forward", CLEAN), ("E3", "W2"): ("forward", CLEAN),
    ("E3", "W3"): ("overlap", IN_TIME), ("E3", "W4"): ("overlap", IN_TIME),
    ("E4", "W1"): ("forward", CLEAN), ("E4", "W2"): ("forward", CLEAN),
    ("E4", "W3"): ("forward", CLEAN), ("E4", "W4"): ("forward", ADJACENT),
}


@pytest.mark.parametrize("pair", sorted(REPORTED_H12))
def test_triple_labels_match_report(pair):
    block, window = pair
    got = label_triple(window, block, 12)
    assert (got.direction, got.label) == REPORTED_H12[pair]


def test_longer_horizon_reaches_further():
    assert label_triple("W4", "E2", 36).label == ADJACENT       # 2010-12 + 36 months touches 2013
    assert label_triple("W3", "E4", 36).label == ADJACENT       # 2012-12 + 36 months touches 2015


def test_clean_months_drop_the_contact_zone():
    months = clean_test_months("E4", 12, "W4")
    assert months[0] == "2016-01" and months[-1] == "2018-12"   # W4 outcomes reach 2015-12
    with pytest.raises(ValueError):
        clean_test_months("E1", 12, "W2")                       # in-time: cannot be cleaned


def test_holm_known_example():
    adj = inf.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_cluster_bootstrap_se_close_to_analytic_for_independent_months():
    rng = np.random.default_rng(0)
    months = np.repeat(np.arange(48), 200)
    diff = rng.normal(0.0, 0.05, size=months.size)
    se = inf.cluster_bootstrap_se(diff, np.ones(months.size), months, B=4000)
    assert se == pytest.approx(0.05 / np.sqrt(months.size), rel=0.1)


def test_autocorrelation_inflates_se():
    rng = np.random.default_rng(1)
    e = rng.normal(size=600)
    ar = np.zeros(600)
    for t in range(1, 600):
        ar[t] = 0.7 * ar[t - 1] + e[t]
    assert inf.inflation(ar) > 1.8
    assert inf.inflation(e) < 1.3


def test_labels():
    assert inf.label_better(True, False, 3, inf.windows_needed(4), True) == "better"
    assert inf.label_better(True, False, 1, 3, True) == "not better"        # significant but too small
    assert inf.label_better(False, True, 0, 3, False) == "reversed"
    assert inf.label_better(False, False, 0, 3, False) == "undetermined"
    assert inf.label_non_inferior(False, 0.001, 18) == "worse than margin"
