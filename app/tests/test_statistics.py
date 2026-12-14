"""Bundle-size weighting of the paired bootstrap, against exact enumeration."""

import itertools
import math
from fractions import Fraction

import pytest

from sec_rag import statistics

# Four bundles of unequal sizes: (query differences). Query-level pooled mean = 3/7.
BUNDLES = {
    "issuer-report-A": [1.0, 1.0, 1.0],
    "issuer-report-B": [-1.0],
    "issuer-report-C": [0.0],
    "issuer-report-D": [1.0, 0.0],
}
REPLICATES = 20000
SEED = 20261020
CONFIDENCE = 0.95

# By hand: the bootstrap draws 4 bundles with replacement (256 equally likely draws) and
# takes the pooled query mean, sum of differences over sum of sizes. Sorted weighted
# replicate values and cumulative probability: -1 (0.39%), -3/4 (1.95%), -1/2 (4.30%),
# ..., 4/5 (96.48%), 9/10 (98.05%), 10/11 (99.61%), 1. The 2.5% quantile lies inside the
# -1/2 atom and the 97.5% quantile inside the 9/10 atom. Averaging the four bundle means
# without weights instead puts them at -5/8 and 3/4, so this case separates the estimands.
WEIGHTED_LOWER = -0.5
WEIGHTED_UPPER = 0.9
UNWEIGHTED_LOWER = -0.625
UNWEIGHTED_UPPER = 0.75


def flatten():
    differences, clusters = [], []
    for name, values in BUNDLES.items():
        differences.extend(values)
        clusters.extend([name] * len(values))
    return differences, clusters


def exact_quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def exact_bounds(weighted):
    bundles = [(Fraction(sum(map(Fraction, v))), len(v)) for v in BUNDLES.values()]
    values = []
    for draw in itertools.product(bundles, repeat=len(bundles)):
        if weighted:
            values.append(sum(total for total, _ in draw) / sum(size for _, size in draw))
        else:
            values.append(sum(total / size for total, size in draw) / len(draw))
    tail = Fraction(1 - CONFIDENCE).limit_denominator(1000) / 2
    return exact_quantile(values, tail), exact_quantile(values, 1 - tail)


def test_hand_derived_bounds_match_exact_enumeration():
    assert [float(x) for x in exact_bounds(weighted=True)] == [WEIGHTED_LOWER, WEIGHTED_UPPER]
    assert [float(x) for x in exact_bounds(weighted=False)] == [
        UNWEIGHTED_LOWER,
        UNWEIGHTED_UPPER,
    ]


def test_bootstrap_retains_bundle_sizes_in_every_replicate():
    differences, clusters = flatten()
    result = statistics.cluster_bootstrap(
        differences, clusters, replicates=REPLICATES, seed=SEED, confidence=CONFIDENCE
    )
    assert result["mean_difference"] == pytest.approx(3 / 7)
    assert result["lower"] == pytest.approx(WEIGHTED_LOWER)
    assert result["upper"] == pytest.approx(WEIGHTED_UPPER)
