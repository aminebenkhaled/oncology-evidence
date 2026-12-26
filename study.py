"""The study: tune on the 2019 topics, freeze everything, then test once on the 2020 topics."""

import copy
import json
from functools import partial

import numpy as np
import pandas as pd

import measure
from data import load_vectors, read_articles, read_qrels, read_topics
from learn import (
    PairwiseRanker,
    RelevanceModel,
    brier,
    calibration_error,
    calibration_table,
    false_evidence_curve,
    safe_threshold,
    shown,
)
from search import BM25, reciprocal_rank_fusion, standardise

NDCG = partial(measure.ndcg, k=10)
RERANK_DEPTH = 100  # The cross-encoder only reads the best articles of the hybrid ranking.
RANKER_SIGNALS = ["bm25", "bm25_title", "dense", "entities", "disease", "trial", "review", "human", "recent"]
TRUST_SIGNALS = ["bm25_share", "dense_raw", "entities", "disease", "trial", "review", "human", "recent"]
TRIALS = ("Clinical Trial", "Randomized Controlled Trial")
REVIEWS = ("Review", "Meta-Analysis", "Systematic Review")


class Engine:
    """The articles, the two BM25 indexes and the vectors, ready to be questioned."""

    def __init__(self, articles, vector_folder, k1=1.5, b=0.75):
        self.articles = articles
        self.ids = sorted(articles)
        self.row_of = {pmid: row for row, pmid in enumerate(self.ids)}
        texts = [f"{articles[i]['title']} {articles[i]['abstract']}" for i in self.ids]
        self.full = BM25(texts, k1, b)
        self.titles = BM25([articles[i]["title"] for i in self.ids], k1, b)
        self.vector_row, self.vectors = load_vectors(vector_folder)

    def tuned(self, k1, b):
        other = copy.copy(self)
        other.full, other.titles = self.full.tuned(k1, b), self.titles.tuned(k1, b)
        return other

    def signals(self, topic, query_vector, pmids=None):
        """One row per article with every signal the models may use."""
        pmids = self.ids if pmids is None else list(pmids)
        rows = np.array([self.row_of[pmid] for pmid in pmids])
        articles = [self.articles[pmid] for pmid in pmids]
        keyword_score = self.full.scores(topic.keywords)[rows]
        dense = self.vectors[[self.vector_row[pmid] for pmid in pmids]] @ query_vector
        years = np.array([article["year"] or 2000 for article in articles], dtype=float)
        table = {
            "bm25_raw": keyword_score,
            "bm25_share": keyword_score / self.full.best_possible(topic.keywords),
            "bm25": standardise(keyword_score),
            "bm25_title": standardise(self.titles.scores(topic.keywords)[rows]),
            "dense_raw": dense,
            "dense": standardise(dense),
            "entities": np.mean([self.full.share_found(name)[rows] for name in topic.entities], axis=0),
            "disease": self.full.share_found(topic.disease)[rows],
            "trial": [any(kind.startswith(TRIALS) for kind in a["types"]) for a in articles],
            "review": [any(kind in REVIEWS for kind in a["types"]) for a in articles],
            "human": ["Humans" in a["mesh"] for a in articles],
            "recent": (years - 2010) / 10,
        }
        return pd.DataFrame(table).astype(float).assign(pmid=pmids)


def trec_engine(paths, k1=1.5, b=0.75):
    return Engine(read_articles(paths.raw / "trec_articles.jsonl.gz"), paths.index / "trec_articles", k1, b)


def load_year(year, paths, engine):
    """One row per (topic, judged article).

    We only rank articles that an expert has graded for the topic ("condensed lists").
    An article nobody read has no known grade, and calling it wrong would be a guess.
    """
    query_row, queries = load_vectors(paths.index / "trec_queries")
    qrels = read_qrels(paths.raw / f"qrels{year}.txt")
    frames = []
    for topic in read_topics(paths.raw / f"topics{year}.xml"):
        judged = qrels[(qrels["topic"] == topic.number) & qrels["pmid"].isin(engine.row_of)]
        if not (judged["grade"] > 0).any():
            continue
        signals = engine.signals(topic, queries[query_row[f"{year}-{topic.number}"]], judged["pmid"])
        frames.append(signals.assign(year=year, topic=topic.number, grade=judged["grade"].to_numpy()))
    return pd.concat(frames, ignore_index=True)


def by_topic(data, function):
    """Apply a function that returns one value per article, topic by topic."""
    result = np.empty(len(data))
    for rows in data.groupby("topic").indices.values():
        result[rows] = function(data.iloc[rows])
    return result


def hybrid(data, k):
    return by_topic(data, lambda t: reciprocal_rank_fusion([t["bm25_raw"], t["dense_raw"]], k))


def top_positions(data, scores):
    """Rank of each article inside its topic, starting at 0."""

    def ranks(topic):
        position = np.empty(len(topic))
        position[measure.rank_by_score(scores[topic.index], topic["pmid"])] = np.arange(len(topic))
        return position

    return by_topic(data, ranks)


def add_cross(data, base, cross):
    """Rerank the first articles with the cross-encoder. The others keep their place, below.

    `cross` is a table with columns year, topic, pmid, score. Returns the reranked score and a signal
    for the learned model, where articles that were not read get the lowest score of the topic.
    """
    merged = data[["year", "topic", "pmid"]].merge(cross, on=["year", "topic", "pmid"], how="left")
    read = merged["score"].to_numpy()
    seen = ~np.isnan(read)
    position = top_positions(data, base)
    reranked = np.where(seen, read + 1e6, -position)

    def signal(topic):
        values = read[topic.index]
        lowest = np.nanmin(values) if seen[topic.index].any() else 0.0
        return standardise(np.where(np.isnan(values), lowest, values))

    return reranked, by_topic(data, signal)


# -------------------- evaluation


def evaluate(data, scores, metric):
    """One value per topic, as a Series indexed by topic number."""
    values = {}
    for topic, rows in data.groupby("topic").indices.items():
        order = measure.rank_by_score(scores[rows], data["pmid"].to_numpy()[rows])
        values[topic] = metric(data["grade"].to_numpy()[rows][order])
    return pd.Series(values).sort_index()


def folds(topics, n=5, seed=0):
    """Split whole topics, never articles: two articles of one topic are not independent."""
    names = np.random.default_rng(seed).permutation(np.unique(topics))
    return [np.isin(topics, part) for part in np.array_split(names, n)]


def cross_fit_ranker(data, signals, l2):
    """Each topic is scored by a model that never saw it."""
    x, scores = data[signals].to_numpy(), np.empty(len(data))
    for held_out in folds(data["topic"].to_numpy()):
        model = PairwiseRanker(l2).fit(
            x[~held_out], data["grade"].to_numpy()[~held_out], data["topic"].to_numpy()[~held_out]
        )
        scores[held_out] = model.score(x[held_out])
    return scores


def cross_fit_probability(data, signals, l2):
    x, relevant = data[signals].to_numpy(), data["grade"].to_numpy() > 0
    probability = np.empty(len(data))
    for held_out in folds(data["topic"].to_numpy()):
        model = RelevanceModel(l2).fit(x[~held_out], relevant[~held_out])
        probability[held_out] = model.probability(x[held_out])
    return probability


# -------------------- step 3: tune on 2019

L2 = [1e-4, 1e-3, 1e-2, 1e-1]


def best(options, score):
    """The option with the highest score, and the score of each option."""
    results = {str(option): float(score(option)) for option in options}
    return max(options, key=lambda option: results[str(option)]), results


def log_loss(probability, relevant):
    p = np.clip(probability, 1e-9, 1 - 1e-9)
    return -np.mean(np.where(relevant, np.log(p), np.log(1 - p)))


def tune(paths, results):
    """Make every choice on the 2019 topics, then freeze them in results/frozen.json."""
    results.mkdir(parents=True, exist_ok=True)
    print("BM25 settings")
    grid = [(k1, b) for k1 in (0.9, 1.2, 1.5, 2.0) for b in (0.3, 0.5, 0.75)]
    engine = trec_engine(paths)

    def bm25_only(option):
        table = load_year(2019, paths, engine.tuned(*option))
        return evaluate(table, table["bm25_raw"].to_numpy(), NDCG).mean()

    (k1, b), bm25_grid = best(grid, bm25_only)
    data = load_year(2019, paths, engine.tuned(k1, b))
    print(f"  k1 = {k1}, b = {b}")

    rrf_k, rrf_grid = best([10, 30, 60, 100], lambda k: evaluate(data, hybrid(data, k), NDCG).mean())
    base = hybrid(data, rrf_k)
    cross = pd.read_csv(paths.index / "cross.csv", dtype={"pmid": str})
    reranked, data["cross"] = add_cross(data, base, cross)
    signals = [*RANKER_SIGNALS, "cross"]

    print("Learned ranker")
    ranker_l2, ranker_grid = best(L2, lambda l2: evaluate(data, cross_fit_ranker(data, signals, l2), NDCG).mean())
    learned = cross_fit_ranker(data, signals, ranker_l2)
    ranker = PairwiseRanker(ranker_l2).fit(data[signals].to_numpy(), data["grade"].to_numpy(), data["topic"].to_numpy())

    relevant = data["grade"].to_numpy() > 0
    trust_l2, _ = best(L2, lambda l2: -log_loss(cross_fit_probability(data, TRUST_SIGNALS, l2), relevant))
    probability = cross_fit_probability(data, TRUST_SIGNALS, trust_l2)
    trust = RelevanceModel(trust_l2).fit(data[TRUST_SIGNALS].to_numpy(), relevant)
    curves = [false_evidence_curve(probability[r], relevant[r]) for r in data.groupby("topic").indices.values()]

    systems = {
        "BM25": data["bm25_raw"].to_numpy(),
        "MedCPT": data["dense_raw"].to_numpy(),
        "Hybrid": base,
        "Hybrid + cross-encoder": reranked,
        "Learned": learned,
    }
    table = {name: evaluate(data, scores, NDCG).mean() for name, scores in systems.items()}
    frozen = {
        "bm25": {"k1": k1, "b": b},
        "rrf_k": rrf_k,
        "ranker": {"signals": signals, "l2": ranker_l2, "w": ranker.w.tolist()},
        "trust": {"signals": TRUST_SIGNALS, "l2": trust_l2, **trust.to_dict()},
        "curves_2019": np.round(curves, 6).tolist(),
        "grids": {"bm25": bm25_grid, "rrf_k": rrf_grid, "ranker_l2": ranker_grid},
        "ndcg10_2019": table,
        "topics_2019": int(data["topic"].nunique()),
        "judgments_2019": len(data),
    }
    (results / "frozen.json").write_text(json.dumps(frozen, indent=1))
    print(f"\n2019 topics: {frozen['topics_2019']}   judgments: {len(data):,}\nnDCG@10 (tuning year, optimistic)")
    print(pd.Series(table).round(3).to_string())
    print("\nWeights of the learned ranker")
    print(pd.Series(ranker.w, signals).sort_values(ascending=False).round(2).to_string())
    return frozen


# -------------------- step 4: test once on 2020

METRICS = {
    "nDCG@10": NDCG,
    "P@10": partial(measure.precision, k=10),
    "R-prec": measure.r_precision,
}
# Written before the test, see the README. Holm corrects for the four comparisons.
COMPARISONS = [("MedCPT", "BM25"), ("Hybrid", "BM25"), ("Hybrid + cross-encoder", "Hybrid"), ("Learned", "Hybrid")]
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5]


def rank_all(data, frozen, cross):
    base = hybrid(data, frozen["rrf_k"])
    reranked, data["cross"] = add_cross(data, base, cross)
    learned = data[frozen["ranker"]["signals"]].to_numpy() @ np.array(frozen["ranker"]["w"])
    return {
        "BM25": data["bm25_raw"].to_numpy(),
        "MedCPT": data["dense_raw"].to_numpy(),
        "Hybrid": base,
        "Hybrid + cross-encoder": reranked,
        "Learned": learned,
    }


def summary(values):
    low, high = measure.bootstrap_interval(values)
    return {"mean": float(np.mean(values)), "low": low, "high": high}


def compare(per_topic):
    rows = []
    for new, old in COMPARISONS:
        gap = (per_topic[new] - per_topic[old]).to_numpy()
        rows.append(
            {
                "new": new,
                "old": old,
                **summary(gap),
                "p": measure.sign_flip_test(gap),
                "wins": int((gap > 0).sum()),
                "losses": int((gap < 0).sum()),
                "detectable": measure.smallest_detectable_effect(gap),
            }
        )
    for row, p in zip(rows, measure.holm([row["p"] for row in rows]), strict=True):
        row["p_holm"] = float(p)
    return rows


def silence(probability, relevant, topics, threshold):
    """What the reader sees at this threshold: errors, number of articles, topics with an answer."""
    wrong, counts = [], []
    for rows in topics:
        kept = shown(probability[rows], threshold)
        wrong.append((~relevant[rows][kept]).mean() if len(kept) else 0.0)
        counts.append(len(kept))
    return float(np.mean(wrong)), float(np.mean(counts)), float(np.mean(np.array(counts) > 0))


def guarantee(probability, relevant, topics, curves_2019, splits=500):
    """Does the promised error hold? Once across years, once between topics of the same year."""
    curves = np.array([false_evidence_curve(probability[r], relevant[r]) for r in topics])
    rng, half, rows = np.random.default_rng(0), len(topics) // 2, []
    for alpha in ALPHAS:
        threshold = safe_threshold(curves_2019, alpha)
        across = silence(probability, relevant, topics, threshold)
        inside = []
        for _ in range(splits):
            order = rng.permutation(len(topics))
            cut = safe_threshold(curves[order[:half]], alpha)
            inside.append(silence(probability, relevant, [topics[i] for i in order[half:]], cut))
        inside = np.mean(inside, axis=0)
        rows.append(
            {
                "alpha": alpha,
                "threshold": threshold if np.isfinite(threshold) else None,
                "error_across": across[0],
                "shown_across": across[1],
                "answered_across": across[2],
                "error_inside": inside[0],
                "shown_inside": inside[1],
                "answered_inside": inside[2],
            }
        )
    return rows


def final_test(paths, folder, again=False):
    """Open the 2020 topics once, with the frozen choices."""
    output = folder / "test_2020.json"
    runs = json.loads(output.read_text())["runs"] if output.exists() else 0
    if runs and not again:
        raise SystemExit("The 2020 topics are already open. A second look is no longer a clean test (--again).")
    frozen = json.loads((folder / "frozen.json").read_text())
    data = load_year(2020, paths, trec_engine(paths, **frozen["bm25"]))
    systems = rank_all(data, frozen, pd.read_csv(paths.index / "cross.csv", dtype={"pmid": str}))

    results, per_topic = {}, None
    for name, metric in METRICS.items():
        values = pd.DataFrame({system: evaluate(data, scores, metric) for system, scores in systems.items()})
        results[name] = {system: summary(values[system].to_numpy()) for system in systems}
        per_topic = values if per_topic is None else per_topic

    # Phase 2: the experts also graded the strength of the evidence. The gains are already exponential.
    strength = read_qrels(paths.raw / "evidence2020.txt").rename(columns={"grade": "gain"})
    graded = data.assign(**systems).merge(strength, on=["topic", "pmid"])
    evidence = {}
    for system in systems:
        table = graded[["topic", "pmid"]].assign(grade=graded["gain"])
        values = evaluate(table, graded[system].to_numpy(), partial(measure.ndcg, k=30, exponential=False)).dropna()
        evidence[system] = summary(values.to_numpy())
    results["Evidence nDCG@30"] = evidence

    relevant = data["grade"].to_numpy() > 0
    topics = list(data.groupby("topic").indices.values())
    model = RelevanceModel.from_dict(frozen["trust"])
    probability = model.probability(data[frozen["trust"]["signals"]].to_numpy())
    share = float(relevant.mean())
    report = {
        "runs": runs + 1,
        "topics": len(topics),
        "judgments": len(data),
        "relevant_share": share,
        "results": results,
        "comparisons": compare(per_topic),
        "per_topic": per_topic.round(4).reset_index(names="topic").to_dict("list"),
        "calibration": {
            "error": calibration_error(probability, relevant),
            "brier": brier(probability, relevant),
            "brier_constant": share * (1 - share),
            "table": calibration_table(probability, relevant).tolist(),
        },
        "guarantee": guarantee(probability, relevant, topics, frozen["curves_2019"]),
    }
    output.write_text(json.dumps(report, indent=1))
    show_test(report)
    return report


def show_test(report):
    print(f"2020 topics: {report['topics']}   judgments: {report['judgments']:,}\n")
    print(
        pd.DataFrame(
            {
                m: {s: f"{v['mean']:.3f} [{v['low']:.3f}, {v['high']:.3f}]" for s, v in r.items()}
                for m, r in report["results"].items()
            }
        ).to_string()
    )
    columns = ["new", "old", "mean", "low", "high", "p_holm", "wins", "losses", "detectable"]
    print(
        "\nnDCG@10, planned comparisons\n"
        + pd.DataFrame(report["comparisons"])[columns].round(3).to_string(index=False)
    )
    c = report["calibration"]
    print(
        f"\nCalibration error: {c['error']:.3f}   Brier: {c['brier']:.3f} (constant guess: {c['brier_constant']:.3f})"
    )
    print("\nPromised and observed error\n" + pd.DataFrame(report["guarantee"]).round(2).to_string(index=False))
