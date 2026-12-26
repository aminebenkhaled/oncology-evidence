"""Learn to rank, and know when to stay silent. The models are written out, with their gradients."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

# -------------------- models


class PairwiseRanker:
    """Learning to rank with a linear score (RankNet loss).

    For two articles i and j of the same topic, with i graded higher than j:
        loss = log(1 + exp(-(s_i - s_j))),  s = X @ w
    Each topic weighs the same, however many pairs it has.
    """

    def __init__(self, l2=1e-2, pairs_per_topic=2000, seed=0):
        self.l2, self.pairs_per_topic, self.seed = l2, pairs_per_topic, seed

    def _pairs(self, grades, topics):
        rng = np.random.default_rng(self.seed)
        better, worse, weight = [], [], []
        for topic in np.unique(topics):
            rows = np.flatnonzero(topics == topic)
            i, j = np.meshgrid(rows, rows, indexing="ij")
            keep = grades[i] > grades[j]
            i, j = i[keep], j[keep]
            if len(i) == 0:
                continue
            if len(i) > self.pairs_per_topic:
                chosen = rng.choice(len(i), self.pairs_per_topic, replace=False)
                i, j = i[chosen], j[chosen]
            better.append(i)
            worse.append(j)
            weight.append(np.full(len(i), 1 / len(i)))
        weight = np.concatenate(weight)
        return np.concatenate(better), np.concatenate(worse), weight / weight.sum()

    def loss(self, w, gaps, weight):
        margins = gaps @ w
        value = weight @ np.logaddexp(0, -margins) + self.l2 * (w @ w)
        gradient = -gaps.T @ (weight * expit(-margins)) + 2 * self.l2 * w
        return value, gradient

    def fit(self, features, grades, topics):
        better, worse, weight = self._pairs(np.asarray(grades), np.asarray(topics))
        gaps = features[better] - features[worse]
        start = np.zeros(features.shape[1])
        self.w = minimize(self.loss, start, args=(gaps, weight), jac=True, method="L-BFGS-B").x
        return self

    def score(self, features):
        return features @ self.w


class RelevanceModel:
    """Logistic regression: the probability that an expert finds the article relevant."""

    def __init__(self, l2=1e-2):
        self.l2 = l2

    def loss(self, w, x, y, weight):
        z = x @ w
        value = weight @ (np.logaddexp(0, z) - y * z) + self.l2 * (w[1:] @ w[1:])
        gradient = x.T @ (weight * (expit(z) - y))
        gradient[1:] += 2 * self.l2 * w[1:]
        return value, gradient

    def _design(self, features):
        return np.column_stack([np.ones(len(features)), (features - self.mean) / self.spread])

    def fit(self, features, relevant):
        features, relevant = np.asarray(features, dtype=float), np.asarray(relevant, dtype=float)
        self.mean, self.spread = features.mean(axis=0), features.std(axis=0) + 1e-9
        x = self._design(features)
        weight = np.full(len(x), 1 / len(x))
        start = np.zeros(x.shape[1])
        self.w = minimize(self.loss, start, args=(x, relevant, weight), jac=True, method="L-BFGS-B").x
        return self

    def probability(self, features):
        return expit(self._design(np.asarray(features, dtype=float)) @ self.w)

    def to_dict(self):
        return {"w": self.w.tolist(), "mean": self.mean.tolist(), "spread": self.spread.tolist()}

    @classmethod
    def from_dict(cls, saved):
        model = cls()
        model.w, model.mean, model.spread = (np.array(saved[name]) for name in ("w", "mean", "spread"))
        return model


# -------------------- honest probabilities, and a threshold with a guarantee

THRESHOLDS = np.linspace(0, 1, 201)


def calibration_table(probability, outcome, bins=10):
    """Group predictions by size, then compare what we announced with what happened."""
    probability, outcome = np.asarray(probability), np.asarray(outcome, dtype=float)
    groups = np.array_split(np.argsort(probability, kind="stable"), bins)
    return np.array([(probability[g].mean(), outcome[g].mean(), len(g)) for g in groups if len(g)])


def calibration_error(probability, outcome, bins=10):
    """Average gap between announced and observed frequency (ECE, equal-size groups)."""
    announced, observed, size = calibration_table(probability, outcome, bins).T
    return float((size * np.abs(announced - observed)).sum() / size.sum())


def brier(probability, outcome):
    return float(np.mean((np.asarray(probability) - np.asarray(outcome, dtype=float)) ** 2))


def false_evidence_curve(probability, relevant, top=10, thresholds=THRESHOLDS):
    """Share of wrong articles among those shown, for each threshold, for one topic.

    We show at most `top` articles, and only those above the threshold. Showing nothing is never wrong.
    The curve can go up and down, so we take the worst value over all stricter thresholds. It then only
    goes down when the threshold rises, which the guarantee below needs.
    """
    order = np.argsort(-np.asarray(probability), kind="stable")[:top]
    p, wrong = np.asarray(probability)[order], ~np.asarray(relevant, dtype=bool)[order]
    raw = np.array([wrong[p >= t].mean() if (p >= t).any() else 0.0 for t in thresholds])
    return np.maximum.accumulate(raw[::-1])[::-1]


def safe_threshold(curves, alpha, thresholds=THRESHOLDS):
    """Conformal risk control (Angelopoulos et al., 2022).

    `curves` has one row per calibration topic. We return the lowest threshold where
        n / (n + 1) * average error + 1 / (n + 1) <= alpha
    If a new topic is drawn like the calibration topics, its expected error is then at most alpha.
    Above 1, nothing is ever shown: this is the answer when alpha is too strict for so few topics.
    """
    curves = np.asarray(curves)
    n = len(curves)
    bound = (n * curves.mean(axis=0) + 1) / (n + 1)
    allowed = np.flatnonzero(bound <= alpha)
    return float(thresholds[allowed[0]]) if len(allowed) else float("inf")


def shown(probability, threshold, top=10):
    """Positions of the articles we dare to show, best first."""
    order = np.argsort(-np.asarray(probability), kind="stable")[:top]
    return order[np.asarray(probability)[order] >= threshold]
