"""Measure a ranking against expert grades, and check whether a difference is real."""

import numpy as np
from scipy import stats

# -------------------- quality: 0 = not relevant, 1 = partly, 2 = definitely


def rank_by_score(scores, ids):
    """Best first. Ties are broken by article id, never by the order of the file."""
    return np.lexsort((np.asarray(ids), -np.asarray(scores, dtype=float)))


def dcg(gains, k):
    gains = np.asarray(gains, dtype=float)[:k]
    return float((gains / np.log2(np.arange(2, len(gains) + 2))).sum())


def ndcg(grades, k=10, exponential=True):
    """`grades` in ranked order, for every judged article of the topic."""
    gains = 2.0 ** np.asarray(grades) - 1 if exponential else np.asarray(grades, dtype=float)
    ideal = dcg(np.sort(gains)[::-1], k)
    return dcg(gains, k) / ideal if ideal > 0 else np.nan


def precision(grades, k=10):
    return float((np.asarray(grades)[:k] > 0).sum() / k)


def r_precision(grades):
    """Precision among the first R articles, where R is the number of relevant ones."""
    relevant = np.asarray(grades) > 0
    total = int(relevant.sum())
    return float(relevant[:total].mean()) if total else np.nan


# -------------------- statistics: one value per topic


def bootstrap_interval(values, level=0.95, draws=10_000, seed=0):
    """Redraw the topics with replacement. The topic is the unit, not the article."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def sign_flip_test(differences, draws=100_000, seed=0):
    """Two-sided paired permutation test.

    If the two systems were equal, each difference could just as well have the opposite sign.
    We flip signs at random and count how often chance does at least as well as the data.
    """
    differences = np.asarray(differences, dtype=float)
    observed = abs(differences.mean())
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < draws:
        size = min(20_000, draws - done)
        signs = rng.choice([-1.0, 1.0], size=(size, len(differences)))
        hits += int((np.abs((signs * differences).mean(axis=1)) >= observed - 1e-12).sum())
        done += size
    return (hits + 1) / (draws + 1)


def holm(p_values):
    """Correct for running several tests. The smallest p-value pays the most."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    factors = len(p_values) - np.arange(len(p_values))
    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p_values[order] * factors))
    return adjusted


def smallest_detectable_effect(differences, power=0.8, alpha=0.05):
    """The true gap we would notice with this many topics. Below it, silence proves nothing."""
    differences = np.asarray(differences, dtype=float)
    n = len(differences)
    quantiles = stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)
    return float(quantiles * differences.std(ddof=1) / np.sqrt(n))
