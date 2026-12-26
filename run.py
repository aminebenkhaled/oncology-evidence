"""Run the study step by step:  python run.py download | encode | tune | test | targets | report"""

import json
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

import study  # noqa: E402
from clinic import DRUGS, RULES, demo_topic, load_interactions, target_ranks  # noqa: E402
from data import (  # noqa: E402
    TREC_FILES,
    Paths,
    download_articles,
    load_vectors,
    read_articles,
    read_qrels,
    read_topics,
    save_part,
    search_pubmed,
)
from search import ARTICLE_MODEL, QUERY_MODEL, CrossEncoder, Encoder  # noqa: E402
from study import RERANK_DEPTH, hybrid, load_year, top_positions, trec_engine  # noqa: E402

RESULTS = Path("results")
SCORES = {"interaction_score": "displayed score", "evidence_score": "evidence score"}


# -------------------- step 1: download

DGIDB = "https://github.com/dgidb/dgidb-data/releases/download/2026-10/interactions.tsv"
ARTICLES_PER_DRUG = 60


def fetch(url, path):
    if path.exists():
        return
    print(f"  {path.name}")
    answer = requests.get(url, timeout=300, headers={"User-Agent": "oncology-evidence"})
    answer.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(answer.content)


def clinic_searches():
    """Articles for the breast cancer demo: trials first, then the rest."""
    for drug in DRUGS:
        base = (
            f'"{drug}"[Title] AND breast[Title/Abstract] AND (metastatic[Title/Abstract] OR advanced[Title/Abstract])'
        )
        yield f"{base} AND clinical trial[Publication Type]", ARTICLES_PER_DRUG // 2
        yield f"{base} AND hasabstract", ARTICLES_PER_DRUG


def download():
    """Step 1. Judgments, articles and drug-gene database. Safe to stop and start again."""
    raw = Paths().raw

    print("TREC topics and judgments")
    for name, url in TREC_FILES.items():
        fetch(url, raw / name)
    judged = pd.concat([read_qrels(raw / f"qrels{year}.txt") for year in (2019, 2020)])
    pmids = sorted(pmid for pmid in judged["pmid"].unique() if pmid.isdigit())
    print(f"Articles graded by experts: {len(pmids):,}")
    found = download_articles(pmids, raw / "trec_articles.jsonl.gz")
    print(f"  {sum(p in found for p in pmids):,} found, {sum(p not in found for p in pmids):,} no longer in PubMed")

    print("Drug-gene interactions (DGIdb)")
    fetch(DGIDB, raw / "interactions.tsv")
    print("Articles for the breast cancer demo")
    listing = raw / "clinic_pmids.txt"
    if not listing.exists():
        ids = [pmid for query, limit in clinic_searches() for pmid in search_pubmed(query, limit)]
        listing.write_text("\n".join(dict.fromkeys(ids)))
    print(f"  {len(download_articles(listing.read_text().split(), raw / 'clinic_articles.jsonl.gz')):,} articles")


# -------------------- step 2: encode

CHUNK = 200  # The work is saved after each group.


def encode_articles(encoder, articles, folder, name):
    done, _ = load_vectors(folder)
    missing = [pmid for pmid in sorted(articles) if pmid not in done]
    start = time.time()
    for first in range(0, len(missing), CHUNK):
        ids = missing[first : first + CHUNK]
        save_part(folder, ids, encoder.encode([(articles[i]["title"], articles[i]["abstract"]) for i in ids]))
        count = first + len(ids)
        left = (time.time() - start) / count * (len(missing) - count) / 60
        print(f"\r  {name}: {count:,} / {len(missing):,}, about {left:.0f} min left   ", end="", flush=True)
    print(f"\r  {name}: {len(articles):,} articles ready" + " " * 30)


def trec_questions(paths):
    return {
        f"{year}-{topic.number}": topic.sentence
        for year in (2019, 2020)
        for topic in read_topics(paths.raw / f"topics{year}.xml")
    }


def demo_questions():
    """Every question the demo can ask, so that it runs without the model and without a connection."""
    topics = [demo_topic(drug, rule["biomarker"]) for rule in RULES for drug in rule["options"]]
    return {topic.sentence: topic.sentence for topic in topics}


def encode_queries(encoder, folder, questions):
    done, _ = load_vectors(folder)
    missing = [name for name in questions if name not in done]
    if missing:
        save_part(folder, missing, encoder.encode([questions[name] for name in missing]))


def read_candidates(paths):
    """The cross-encoder reads the best articles of the hybrid ranking. No grade is used here."""
    output = paths.index / "cross.csv"
    done = pd.read_csv(output, dtype={"pmid": str}) if output.exists() else pd.DataFrame(columns=["year", "topic"])
    done = set(zip(done["year"], done["topic"], strict=True))
    articles = read_articles(paths.raw / "trec_articles.jsonl.gz")
    model, engine = None, trec_engine(paths)
    for year in (2019, 2020):
        data = load_year(year, paths, engine)
        data = data[top_positions(data, hybrid(data, k=60)) < RERANK_DEPTH]
        sentences = {t.number: t.sentence for t in read_topics(paths.raw / f"topics{year}.xml")}
        for topic, rows in data.groupby("topic"):
            if (year, topic) in done:
                continue
            model = model or CrossEncoder()
            texts = [f"{articles[p]['title']} {articles[p]['abstract']}" for p in rows["pmid"]]
            scored = rows[["year", "topic", "pmid"]].assign(score=model.scores(sentences[topic], texts))
            scored.to_csv(output, mode="a", header=not output.exists(), index=False)
            print(f"\r  cross-encoder: {year}, topic {topic}   ", end="", flush=True)
    print("\r  cross-encoder: done" + " " * 20)


def encode():
    """Step 2. Read every article with MedCPT. Slow, but it saves its work as it goes."""
    paths = Paths()
    encoder = Encoder(QUERY_MODEL, max_length=64)
    print(f"Device: {encoder.device}")
    encode_queries(encoder, paths.index / "trec_queries", trec_questions(paths))
    encode_queries(encoder, paths.index / "clinic_queries", demo_questions())
    encoder = Encoder(ARTICLE_MODEL, max_length=512)
    for name in ("clinic_articles", "trec_articles"):
        articles = read_articles(paths.raw / f"{name}.jsonl.gz")
        if articles:
            encode_articles(encoder, articles, paths.index / name, name)
    read_candidates(paths)


# -------------------- bonus: targets


def targets():
    """Bonus. Which DGIdb score puts the real target of a drug first?"""
    interactions = load_interactions(Paths().raw / "interactions.tsv")
    ranks = {score: target_ranks(interactions, score) for score in SCORES}
    genes = interactions.groupby("drug")["gene"].nunique()
    found = {
        score: {"first": int((r == 1).sum()), "median": float(r.median()), "ranks": r.to_dict()}
        for score, r in ranks.items()
    }
    found["drugs"], found["genes_per_drug"] = len(ranks["evidence_score"]), float(genes.median())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "targets.json").write_text(json.dumps(found, indent=1))
    print(f"Drugs with a known target in DGIdb: {found['drugs']}, {found['genes_per_drug']:.0f} genes each (median)")
    for score, name in SCORES.items():
        print(f"  {name}: target first for {found[score]['first']} drugs, median rank {found[score]['median']:.0f}")


# -------------------- step 5: report

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a85"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "figure.dpi": 150,
        "font.size": 10,
        "legend.frameon": False,
    }
)


def save(figure, name):
    Path("figures").mkdir(exist_ok=True)
    figure.savefig(f"figures/{name}.png")
    plt.close(figure)


def draw_systems(report):
    results = report["results"]["nDCG@10"]
    names = list(results)[::-1]
    mean, low, high = (np.array([results[name][key] for name in names]) for key in ("mean", "low", "high"))
    figure, ax = plt.subplots(figsize=(7, 2.9), layout="constrained")
    ax.errorbar(mean, names, xerr=[mean - low, high - mean], fmt="o", color=BLUE, markersize=7, capsize=3)
    for y, value in enumerate(mean):
        ax.annotate(f"{value:.3f}", (value, y), xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set_ylim(-0.5, len(names) - 0.3)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel(f"nDCG@10, mean of {report['topics']} topics with 95% interval")
    ax.set_title("Quality of the first ten articles, 2020 topics")
    save(figure, "systems")


def draw_topics(report):
    table = report["per_topic"]
    gap = np.sort(np.array(table["Learned"]) - np.array(table["Hybrid"]))
    figure, ax = plt.subplots(figsize=(7, 2.9), layout="constrained")
    ax.bar(range(len(gap)), gap, color=np.where(gap > 0, BLUE, ORANGE), width=0.75)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks([])
    ax.set_xlabel("one bar per topic")
    ax.set_ylabel("gap in nDCG@10")
    better, worse = int((gap > 0).sum()), int((gap < 0).sum())
    ax.set_title(f"Learned ranker against hybrid: better on {better} topics, worse on {worse}")
    save(figure, "topics")


def draw_trust(report):
    figure, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.6), layout="constrained")
    announced, observed, _ = np.array(report["calibration"]["table"]).T
    top = max(announced.max(), observed.max()) * 1.1
    left.plot([0, top], [0, top], color=GREY, linestyle="--", linewidth=1)
    left.plot(announced, observed, "o-", color=BLUE)
    left.set(xlabel="announced probability", ylabel="share that experts found relevant", title="Are the odds honest?")

    alpha = [row["alpha"] for row in report["guarantee"]]
    right.plot([0, 0.55], [0, 0.55], color=GREY, linestyle="--", linewidth=1)
    for key, name, color in (("inside", "tuned on 2020 topics", BLUE), ("across", "tuned on 2019 topics", ORANGE)):
        right.plot(alpha, [row[f"error_{key}"] for row in report["guarantee"]], "o-", color=color, label=name)
    right.set(xlabel="promised error, at most", ylabel="observed error", title="Is the promise kept?")
    right.legend()
    save(figure, "trust")


def draw_targets(ranks):
    shown = ranks["interaction_score"]["ranks"]
    drugs = sorted(shown, key=lambda drug: (shown[drug], drug))
    before = np.array([shown[drug] for drug in drugs])
    after = np.array([ranks["evidence_score"]["ranks"][drug] for drug in drugs])
    figure, ax = plt.subplots(figsize=(7, 5.6), layout="constrained")
    ax.hlines(range(len(drugs)), after, before, color="#d5d5d0", linewidth=2)
    ax.scatter(before, range(len(drugs)), color=ORANGE, label="sorted by displayed score", zorder=3)
    ax.scatter(after, range(len(drugs)), color=BLUE, label="sorted by evidence score", zorder=4)
    ax.set_yticks(range(len(drugs)), drugs)
    ax.set_xlabel("rank of the real target (1 = first)")
    ax.set_title("DGIdb: where does the real target of the drug appear?")
    ax.legend(loc="lower right")
    save(figure, "targets")


def markdown(header, rows):
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def numbers(report):
    results = report["results"]
    quality = markdown(
        ["2020 topics", *results],
        [[name, *[f"{results[m][name]['mean']:.3f}" for m in results]] for name in results["nDCG@10"]],
    )
    tests = markdown(
        ["nDCG@10", "gap", "95% interval", "p (Holm)", "topics won / lost", "smallest visible gap"],
        [
            [
                f"{row['new']} vs {row['old']}",
                f"{row['mean']:+.3f}",
                f"{row['low']:+.3f} to {row['high']:+.3f}",
                f"{row['p_holm']:.3f}" if row["p_holm"] >= 0.001 else "< 0.001",
                f"{row['wins']} / {row['losses']}",
                f"{row['detectable']:.3f}",
            ]
            for row in report["comparisons"]
        ],
    )
    promise = markdown(
        ["promised error", "observed, same year", "articles shown", "observed, tuned on 2019", "articles shown"],
        [
            [
                f"{row['alpha']:.0%}",
                f"{row['error_inside']:.0%}",
                f"{row['shown_inside']:.1f}",
                f"{row['error_across']:.0%}",
                f"{row['shown_across']:.1f}",
            ]
            for row in report["guarantee"]
        ],
    )
    size = (
        f"{report['topics']} topics, {report['judgments']:,} expert judgments, {report['relevant_share']:.0%} relevant."
    )
    return f"{size}\n\n{quality}\n\n{tests}\n\n{promise}"


def report():
    """Step 5. Draw the figures and copy the numbers into README.md. No number is typed by hand."""
    tested, ranks = RESULTS / "test_2020.json", RESULTS / "targets.json"
    if ranks.exists():
        draw_targets(json.loads(ranks.read_text()))
    if tested.exists():
        final = json.loads(tested.read_text())
        for draw in (draw_systems, draw_topics, draw_trust):
            draw(final)
        readme = Path("README.md")
        block = f"<!-- numbers -->\n{numbers(final)}\n<!-- /numbers -->"
        pattern = r"<!-- numbers -->.*<!-- /numbers -->"
        readme.write_text(
            re.sub(pattern, lambda _: block, readme.read_text(encoding="utf8"), flags=re.S), encoding="utf8"
        )
    print("Figures saved in figures/, README.md updated")


# -------------------- choose the step

STEPS = {
    "download": download,
    "encode": encode,
    "tune": lambda: study.tune(Paths(), RESULTS),
    "test": lambda: study.final_test(Paths(), RESULTS, again="--again" in sys.argv),
    "targets": targets,
    "report": report,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        raise SystemExit(__doc__)
    STEPS[sys.argv[1]]()
