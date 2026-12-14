"""Statistics of the evaluations: quantiles and the paired cluster bootstrap."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import fmean


def quantile(ordered, probability):
    """The ``probability`` quantile of the sorted ``ordered`` values, by linear interpolation."""
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def cluster_bootstrap(
    differences: list[float], clusters: list[str], *, replicates: int, seed: int, confidence: float
) -> dict:
    """Resample bundles with replacement, retaining every query in each draw.

    The estimand is the paired mean over queries, so variable bundle sizes are
    retained in both the numerator and denominator of each bootstrap replicate.
    A repeated bundle contributes all its queries once per sampled occurrence.
    """
    if not differences or len(differences) != len(clusters):
        raise ValueError("differences and clusters must have equal nonzero length")
    if replicates < 1 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap parameters")
    grouped = defaultdict(list)
    for delta, cluster in zip(differences, clusters, strict=True):
        if not math.isfinite(delta) or not -1 <= delta <= 1 or not cluster:
            raise ValueError("invalid paired difference or cluster")
        grouped[cluster].append(delta)
    if len(grouped) < 2:
        raise ValueError("at least two independent bundles are required")
    bundles = [(sum(grouped[key]), len(grouped[key])) for key in sorted(grouped)]
    rng = random.Random(seed)
    means = []
    for _ in range(replicates):
        draws = rng.choices(bundles, k=len(bundles))
        means.append(sum(total for total, _ in draws) / sum(count for _, count in draws))
    means.sort()
    tail = (1 - confidence) / 2
    return {
        "mean_difference": fmean(differences),
        "lower": quantile(means, tail),
        "upper": quantile(means, 1 - tail),
        "clusters": len(bundles),
        "queries": len(differences),
        "replicates": replicates,
        "seed": seed,
        "confidence": confidence,
    }
