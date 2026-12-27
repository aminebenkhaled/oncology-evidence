"""All the checks. Run them with:  python -m pytest"""

import gzip
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

import data
import study
from clinic import (
    DRUGS,
    GENES,
    RULES,
    EvidenceSearch,
    all_of,
    any_of,
    best_passage,
    demo_topic,
    explain,
    load_interactions,
    read_gene,
    read_her2,
    read_patient,
    read_regimen,
    recommend,
    target_ranks,
)
from data import Paths, read_qrels, read_topics, save_part
from learn import PairwiseRanker, RelevanceModel, calibration_error, false_evidence_curve, safe_threshold, shown
from measure import (
    bootstrap_interval,
    holm,
    ndcg,
    precision,
    r_precision,
    rank_by_score,
    sign_flip_test,
    smallest_detectable_effect,
)
from run import demo_questions
from search import BM25, CrossEncoder, Encoder, reciprocal_rank_fusion, standardise, tokenise
from study import folds, load_year, trec_engine

ROOT = Path(__file__).parent


# -------------------- a small fake TREC, in the real file formats

WORDS = [f"word{i}" for i in range(400)]


def fake_study(root, topics=24, judged=60, signal=1.0, seed=0):
    """`signal` = 0 makes vectors that say nothing about the grade."""
    rng = np.random.default_rng(seed)
    paths = Paths(root)
    paths.raw.mkdir(parents=True)
    articles, vectors, cross = [], [], []
    for year in (2019, 2020):
        xml, qrels, evidence, names, queries = ["<topics>"], [], [], [], []
        for number in range(1, topics + 1):
            gene, disease, drug = f"GENE{number}", f"disease{number} cancer", f"drug{number}"
            treatment = f"<treatment>{drug}</treatment>" if year == 2020 else "<demographic>60-year-old</demographic>"
            xml.append(f'<topic number="{number}"><disease>{disease}</disease><gene>{gene}</gene>{treatment}</topic>')
            query = rng.normal(size=16)
            names.append(f"{year}-{number}")
            queries.append(query)
            share = rng.uniform(0.1, 0.5)
            for i in range(judged):
                pmid = str(year * 100_000 + number * 1000 + i)
                grade = int(rng.random() < share) * int(rng.integers(1, 3))
                body = list(rng.choice(WORDS, 40))
                for word in (gene, disease, drug):
                    if rng.random() < 0.25 + 0.3 * grade:
                        body.insert(int(rng.integers(40)), word)
                articles.append(
                    {
                        "pmid": pmid,
                        "title": " ".join(rng.choice(WORDS, 6)),
                        "abstract": " ".join(body),
                        "year": int(rng.integers(2000, 2020)),
                        "mesh": ["Humans"] if rng.random() < 0.7 else [],
                        "types": ["Clinical Trial, Phase II"] if rng.random() < 0.2 else ["Journal Article"],
                    }
                )
                vectors.append(signal * 0.12 * grade * query + rng.normal(size=16) * 0.6)
                qrels.append(f"{number} 0 {pmid} {grade}")
                if grade:
                    evidence.append(f"{number} 0 {pmid} {rng.choice([0, 1, 2, 4, 8])}")
                if rng.random() < 0.6:
                    cross.append((year, number, pmid, grade + rng.normal()))
        (paths.raw / f"topics{year}.xml").write_text("".join([*xml, "</topics>"]))
        (paths.raw / f"qrels{year}.txt").write_text("\n".join(qrels))
        (paths.raw / f"evidence{year}.txt").write_text("\n".join(evidence))
        assert len(read_topics(paths.raw / f"topics{year}.xml")) == topics
        save_part(paths.index / "trec_queries", names, np.array(queries))
    with gzip.open(paths.raw / "trec_articles.jsonl.gz", "wt") as file:
        file.writelines(json.dumps(article) + "\n" for article in articles)
    save_part(paths.index / "trec_articles", [a["pmid"] for a in articles], np.array(vectors))
    pd.DataFrame(cross, columns=["year", "topic", "pmid", "score"]).to_csv(paths.index / "cross.csv", index=False)
    return paths


# -------------------- tests

TITLES = [
    "Alpelisib plus fulvestrant in PIK3CA mutated advanced breast cancer",
    "Fulvestrant in advanced breast cancer",
    "Neoadjuvant chemotherapy in early breast cancer",
    "Targeted therapy in lung cancer",
]


def test_words_with_digits_survive():
    assert tokenise("PIK3CA and BRAF (V600E)") == ["pik3ca", "braf", "v600e"]


def test_one_spelling_per_idea():
    assert tokenise("HER2/neu") == tokenise("HER-2") == tokenise("ERBB2") == ["erbb2"]
    assert tokenise("NSCLC") == tokenise("non-small cell lung carcinoma")


def slow_bm25(query, texts, k1=1.5, b=0.75):
    """The formula, word by word, with no trick."""
    documents = [tokenise(text) for text in texts]
    average = sum(map(len, documents)) / len(documents)
    scores = []
    for words in documents:
        score = 0
        for word in tokenise(query):
            containing = sum(word in other for other in documents)
            if containing == 0:
                continue
            idf = math.log((len(documents) - containing + 0.5) / (containing + 0.5) + 1)
            tf = words.count(word)
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(words) / average))
        scores.append(score)
    return scores


def test_matrix_gives_the_same_scores_as_the_formula():
    rng = np.random.default_rng(0)
    texts = TITLES + [" ".join(rng.choice(list("abcdefgh"), rng.integers(1, 30))) for _ in range(50)]
    for query in ("alpelisib PIK3CA breast", "b b c unknown", "nothing here"):
        for k1, b in ((1.5, 0.75), (0.9, 0.3)):
            expected = pytest.approx(slow_bm25(query, texts, k1, b))
            assert BM25(texts, k1, b).scores(query) == expected
            assert BM25(texts).tuned(k1, b).scores(query) == expected


def test_the_rare_words_win():
    scores = BM25(TITLES).scores("alpelisib PIK3CA breast")
    assert scores.argmax() == 0 and scores[3] == 0


def test_no_article_beats_the_ceiling():
    engine = BM25(TITLES + ["alpelisib " * 200])
    for query in ("alpelisib", "alpelisib unknown", "breast cancer"):
        assert engine.scores(query).max() < engine.best_possible(query)


def test_share_found():
    assert BM25(TITLES).share_found("PIK3CA breast").tolist() == [1, 0.5, 0.5, 0]
    assert BM25(TITLES).share_found("absent breast").tolist() == [0.5, 0.5, 0.5, 0]


def test_fusion_by_hand():
    # Ranks: P1 = 1 and 2, P2 = 2 and 1, P3 = 3 and 3.
    assert reciprocal_rank_fusion([[9, 5, 1], [0.2, 0.9, 0.1]]) == pytest.approx([1 / 61 + 1 / 62] * 2 + [2 / 63])


def test_fusion_ignores_the_scale():
    a, b = np.array([3.0, 1.0, 2.0]), np.array([0.1, 0.3, 0.2])
    assert reciprocal_rank_fusion([a * 1000, b]) == pytest.approx(reciprocal_rank_fusion([a, b]))


def test_standardise_constant_scores():
    assert standardise([4, 4, 4]).tolist() == [0, 0, 0]


def test_metrics_by_hand():
    grades = [2, 0, 1, 0, 2, 0, 1]
    got = 3 + 1 / 2 + 3 / math.log2(6)
    perfect = 3 + 3 / math.log2(3) + 1 / 2 + 1 / math.log2(5)
    assert ndcg(grades, 5) == pytest.approx(got / perfect)
    assert precision(grades, 5) == 3 / 5
    assert r_precision(grades) == 2 / 4


def test_precision_counts_the_empty_places():
    assert precision([1, 1], 10) == 0.2


def test_ties_do_not_depend_on_the_file_order():
    ids = np.array(["b", "a", "c"])
    assert ids[rank_by_score([1, 1, 2], ids)].tolist() == ["c", "a", "b"]
    assert ids[::-1][rank_by_score([2, 1, 1], ids[::-1])].tolist() == ["c", "a", "b"]


def test_sign_flip_matches_the_exact_answer():
    gaps = np.array([0.1, 0.3, -0.05, 0.2, 0.15, 0.02, -0.1, 0.25])
    means = [abs(np.dot(signs, gaps)) for signs in product([-1, 1], repeat=len(gaps))]
    exact = np.mean(np.array(means) >= abs(gaps.sum()) - 1e-12)
    assert sign_flip_test(gaps) == pytest.approx(exact, abs=0.005)


def test_sign_flip_is_honest_when_nothing_happens():
    rng = np.random.default_rng(0)
    p = [sign_flip_test(rng.normal(size=20), draws=1000, seed=i) for i in range(400)]
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.085


def test_holm_by_hand():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_covers_the_truth():
    rng = np.random.default_rng(0)
    inside = [
        low < 0.3 < high
        for low, high in (bootstrap_interval(rng.normal(0.3, 0.2, 31), draws=1000, seed=i) for i in range(2000))
    ]
    # Announced: 95%. With 31 topics the simple bootstrap is a little too sure of itself.
    assert 0.92 < np.mean(inside) < 0.96


def test_detectable_effect_is_detected_as_often_as_promised():
    rng = np.random.default_rng(0)
    pilot = rng.normal(0, 0.2, 31)
    effect = smallest_detectable_effect(pilot)
    p = [sign_flip_test(rng.normal(effect, pilot.std(ddof=1), 31), draws=1000, seed=i) for i in range(400)]
    assert np.mean(np.array(p) < 0.05) == pytest.approx(0.8, abs=0.06)


def ranking_data(rng, topics=15, size=40):
    x = rng.normal(size=(topics * size, 4))
    truth = np.array([1.5, -1.0, 0.5, 0.0])
    grades = np.digitize(x @ truth + rng.normal(size=len(x)), [0.5, 2])
    return x, grades, np.repeat(np.arange(topics), size), truth


def test_ranker_gradient_and_recovery():
    x, grades, topics, truth = ranking_data(np.random.default_rng(0))
    ranker = PairwiseRanker(l2=1e-3)
    better, worse, weight = ranker._pairs(grades, topics)
    gaps = x[better] - x[worse]
    w = np.array([0.3, -0.2, 0.1, 0.5])
    assert check_grad(lambda v: ranker.loss(v, gaps, weight)[0], lambda v: ranker.loss(v, gaps, weight)[1], w) < 1e-5
    assert (grades[better] > grades[worse]).all() and (topics[better] == topics[worse]).all()
    learned = ranker.fit(x, grades, topics).w
    assert learned @ truth / np.linalg.norm(learned) / np.linalg.norm(truth) > 0.98


def test_relevance_model_gradient_and_calibration():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 3)) * [1, 5, 0.1] + [0, 10, 3]
    truth = 1 / (1 + np.exp(-(x[:, 0] + 0.2 * (x[:, 1] - 10) - 1)))
    y = rng.random(4000) < truth
    model = RelevanceModel(1e-4).fit(x, y)
    design, weight, w = model._design(x), np.full(4000, 1 / 4000), np.array([0.1, 0.2, -0.3, 0.4])
    args = (design, y.astype(float), weight)
    assert check_grad(lambda v: model.loss(v, *args)[0], lambda v: model.loss(v, *args)[1], w) < 1e-5
    assert np.abs(model.probability(x) - truth).mean() < 0.02
    assert calibration_error(model.probability(x), y) < 0.03
    assert RelevanceModel.from_dict(model.to_dict()).probability(x) == pytest.approx(model.probability(x))


def test_calibration_error_catches_a_liar():
    outcome = np.random.default_rng(0).random(5000) < 0.3
    assert calibration_error(np.full(5000, 0.3), outcome) < 0.03
    assert calibration_error(np.full(5000, 0.9), outcome) == pytest.approx(0.6, abs=0.03)


def test_error_curve_by_hand():
    curve = false_evidence_curve([0.9, 0.8, 0.4], [True, False, True], thresholds=np.array([0, 0.5, 0.85, 1]))
    # All three: 1/3 wrong. Two: 1/2 wrong. One: none. Made monotone, the first value becomes 1/2.
    assert curve.tolist() == [0.5, 0.5, 0, 0]


def test_strict_promise_with_few_topics_means_silence():
    assert safe_threshold(np.zeros((8, 201)), alpha=0.1) == float("inf")
    assert safe_threshold(np.zeros((9, 201)), alpha=0.1) == 0
    assert len(shown([0.9, 0.5], float("inf"))) == 0


def test_guarantee_holds_on_new_topics():
    """Simulate many studies. The average error on a new topic must stay under the promise."""
    rng = np.random.default_rng(0)

    def topic():
        p = rng.beta(1, 2, 50)
        bias = rng.uniform(-0.3, 0.1)  # Some topics are much harder than the model believes.
        return p, rng.random(50) < np.clip(p + bias, 0, 1)

    for alpha in (0.2, 0.4):
        errors = []
        for _ in range(400):
            threshold = safe_threshold([false_evidence_curve(*topic()) for _ in range(30)], alpha)
            p, relevant = topic()
            kept = shown(p, threshold)
            errors.append((~relevant[kept]).mean() if len(kept) else 0)
        assert np.mean(errors) < alpha + 0.02


def verdicts(data):
    return {option.rule: option.verdict for option in recommend(read_patient(data))}


def luminal(**changes):
    """ER+/HER2-, PIK3CA mutated, progression on palbociclib and letrozole."""
    genes = dict.fromkeys(["PIK3CA", "AKT1", "PTEN", "ESR1", "BRCA1", "BRCA2", "PALB2"], "wild type")
    return {
        "biomarkers": {"ER": "positive", "PgR": "positive", "HER2": "0", **genes, "PIK3CA": "mutated"},
        "treatment_history": [{"regimen": "palbociclib + letrozole", "progression": True}],
        "lab_values": {"HbA1c": 5.5},
        **changes,
    }


def test_three_answers():
    assert all_of([True, None, False]) is False
    assert all_of([True, None]) is None
    assert any_of([None, True]) is True
    assert any_of([False, None]) is None
    assert all_of([]) is True


def test_drug_names_give_their_class():
    drugs, classes, unread = read_regimen("Palbociclib + letrozole")
    assert drugs == {"palbociclib", "letrozole"} and not unread
    assert {"CDK4/6 inhibitor", "aromatase inhibitor", "endocrine therapy"} <= classes


def test_an_antibody_drug_conjugate_is_not_the_antibody():
    assert read_regimen("T-DXd")[0] == read_regimen("trastuzumab deruxtecan")[0] == {"trastuzumab deruxtecan"}
    assert read_regimen("trastuzumab + docetaxel")[0] == {"trastuzumab", "docetaxel"}


def test_class_names_are_read_too():
    _, classes, unread = read_regimen("CDK4/6 inhibitor + AI")
    assert {"CDK4/6 inhibitor", "aromatase inhibitor"} <= classes and not unread
    assert read_regimen("mysterymab + fulvestrant")[2] == ["mysterymab"]


@pytest.mark.parametrize(
    ("score", "ish", "expected"),
    [
        ("3+", None, (True, False)),
        ("IHC 1+", None, (False, True)),
        ("0", None, (False, False)),
        ("2+", "amplified", (True, False)),
        ("2+", "negative", (False, True)),
        ("2+", None, (None, None)),
        ("positive", None, (True, False)),
        ("negative", None, (False, None)),
        (None, None, (None, None)),
    ],
)
def test_her2(score, ish, expected):
    assert read_her2(score, ish) == expected


def test_gene_origin():
    assert read_gene("germline mutation") == (True, True)
    assert read_gene("mutated") == (True, None)
    assert read_gene("wild_type") == (False, False)
    assert read_gene("??") == (None, None)


def test_main_case():
    found = verdicts(luminal())
    assert found["alpelisib_fulvestrant"] == found["capivasertib_fulvestrant"] == "recommended"
    assert "everolimus_exemestane" not in found and "her2_first_line" not in found


def test_a_missing_test_is_asked_for():
    patient = luminal(lab_values={})
    option = next(o for o in recommend(read_patient(patient)) if o.rule == "alpelisib_fulvestrant")
    assert option.verdict == "discuss" and "HbA1c" in option.missing[0]


def test_uncontrolled_diabetes_rules_it_out():
    assert verdicts(luminal(lab_values={"HbA1c": "9,1 %"}))["alpelisib_fulvestrant"] == "ruled out"


def test_brca_must_be_inherited():
    patient = luminal()
    for value, verdict in (("germline mutation", "recommended"), ("mutated", "discuss"), ("somatic mutation", None)):
        patient["biomarkers"]["BRCA1"] = value
        assert verdicts(patient).get("parp_luminal_brca") == verdict


def test_same_class_is_not_proposed_after_a_failure():
    patient = luminal()
    patient["biomarkers"]["BRCA2"] = "germline mutation"
    patient["treatment_history"].append({"regimen": "olaparib", "progression": True})
    assert verdicts(patient)["parp_luminal_brca"] == "ruled out"


def test_her2_low_needs_chemotherapy_first():
    patient = luminal()
    patient["biomarkers"]["HER2"] = "1+"
    assert "tdxd_her2_low" not in verdicts(patient)
    patient["treatment_history"].append({"regimen": "capecitabine", "progression": True})
    assert verdicts(patient)["tdxd_her2_low"] == "recommended"


def test_her2_low_has_its_own_rule_in_triple_negative():
    history = [{"regimen": "paclitaxel"}, {"regimen": "capecitabine"}]
    patient = {"biomarkers": {"ER": "negative", "PgR": "negative", "HER2": "1+"}, "treatment_history": history}
    found = {option.rule: option for option in recommend(read_patient(patient))}
    assert "tdxd_her2_low" not in found
    assert (found["tnbc_tdxd_her2_low"].level, found["tnbc_tdxd_her2_low"].grade) == ("II", "B")


def test_unreadable_history_is_unknown_not_false():
    patient = luminal(treatment_history=[{"regimen": "mysterymab", "progression": True}])
    assert verdicts(patient)["alpelisib_fulvestrant"] == "discuss"


@pytest.mark.parametrize(
    "data",
    [
        {},
        None,
        {"biomarkers": None},
        {"biomarkers": {"ER": 3, "HER2": "?"}},
        {"treatment_history": [{}]},
        {"biomarkers": {"TMB": "high?"}},
    ],
)
def test_broken_files_never_crash(data):
    patient = read_patient(data)
    for option in recommend(patient):
        assert option.verdict != "recommended"
        explain(option)


def test_nothing_is_proposed_without_the_subtype():
    patient = read_patient({"biomarkers": {"ER": "positive"}, "treatment_history": []})
    assert recommend(patient) == []
    assert any("before this is known: HER2" in warning for warning in patient.warnings)


def test_the_knowledge_files_agree_with_each_other():
    for rule in RULES:
        for drug in [*rule["options"], *rule.get("with", [])]:
            assert drug in DRUGS, drug
        assert rule["level"] in {"I", "II", "III"} and rule["grade"] in {"A", "B", "C"}
    for name, drug in DRUGS.items():
        for gene in drug["targets"]:
            assert gene in GENES, (name, gene)


def test_every_patient_gives_a_readable_answer():
    patients = json.loads((ROOT / "patients.json").read_text(encoding="utf8"))
    assert len(patients) >= 5
    for patient in patients:
        for option in recommend(read_patient(patient)):
            assert explain(option).startswith("Proposed because of")


def test_target_rank(tmp_path):
    table = pd.DataFrame(
        {
            "gene_name": ["MTOR", "MTOR", "TSC1", "MTOR"],
            "drug_name": ["EVEROLIMUS"] * 3 + ["ASPIRIN"],
            "interaction_types": ["inhibitor", None, None, None],
            "interaction_score": [0.2, 0.2, 2.6, 9],
            "evidence_score": [40, 40, 3, 1],
        }
    )
    (tmp_path / "i.tsv").write_text("# version\n" + table.to_csv(sep="\t", index=False))
    interactions = load_interactions(tmp_path / "i.tsv")
    assert target_ranks(interactions, "interaction_score").to_dict() == {"everolimus": 2}
    assert target_ranks(interactions, "evidence_score").to_dict() == {"everolimus": 1}
    assert interactions.set_index("gene").loc["MTOR", "kind"] == "inhibitor"


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    folder = tmp_path_factory.mktemp("finished")
    paths = fake_study(folder / "data")
    frozen = study.tune(paths, folder / "results")
    return folder, paths, frozen, study.final_test(paths, folder / "results")


def test_the_better_signals_win(finished):
    score = {name: value["mean"] for name, value in finished[3]["results"]["nDCG@10"].items()}
    assert score["Hybrid"] > score["BM25"] and score["Learned"] > score["BM25"]


def test_the_test_year_opens_only_once(finished):
    folder, paths, *_ = finished
    with pytest.raises(SystemExit):
        study.final_test(paths, folder / "results")


def test_2020_grades_never_reach_the_tuning(finished, tmp_path):
    folder, paths, frozen, _ = finished
    lines = (paths.raw / "qrels2020.txt").read_text().splitlines()
    try:
        flipped = [f"{line[:-1]}{2 - int(line[-1])}" for line in lines]
        (paths.raw / "qrels2020.txt").write_text("\n".join(flipped))
        assert study.tune(paths, tmp_path) == frozen
    finally:
        (paths.raw / "qrels2020.txt").write_text("\n".join(lines))


def test_promise_kept_between_topics_of_the_same_year(finished):
    for row in finished[3]["guarantee"]:
        assert row["error_inside"] <= row["alpha"] + 0.02


def test_folds_never_cut_a_topic():
    topics = np.repeat(np.arange(17), 5)
    parts = folds(topics)
    assert np.sum(parts, axis=0).tolist() == [1] * len(topics)
    for part in parts:
        assert not set(topics[part]) & set(topics[~part])


def test_one_row_per_judgment(finished):
    data = load_year(2020, finished[1], trec_engine(finished[1]))
    assert len(data) == len(read_qrels(finished[1].raw / "qrels2020.txt"))
    assert not data.isna().any().any() and not data.duplicated(["topic", "pmid"]).any()


def test_read_real_formats(tmp_path):
    (tmp_path / "t.xml").write_text(
        '<topics task="2020 TREC Precision Medicine"><topic number="7"><disease>ovarian cancer</disease>'
        "<gene>BRCA1</gene><treatment>Olaparib</treatment></topic></topics>"
    )
    topic = read_topics(tmp_path / "t.xml")[0]
    assert topic.sentence == "Olaparib for ovarian cancer with BRCA1 alteration"
    assert topic.entities == ["BRCA1", "Olaparib"]
    (tmp_path / "q.txt").write_text("7 0 123 2\n7 0 124 0\n7 0 125 -1\n")
    assert read_qrels(tmp_path / "q.txt").to_dict("list") == {"topic": [7, 7], "pmid": ["123", "124"], "grade": [2, 0]}


XML = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID Version="1">11</PMID><Article>
<Journal><JournalIssue><PubDate><MedlineDate>1998 Dec-1999 Jan</MedlineDate></PubDate></JournalIssue></Journal>
<ArticleTitle>Effect of <i>BRCA1</i> loss.</ArticleTitle><Abstract><AbstractText Label="AIM">One.</AbstractText>
<AbstractText Label="RESULTS">Two <b>three</b>.</AbstractText></Abstract><PublicationTypeList>
<PublicationType UI="D016428">Journal Article</PublicationType></PublicationTypeList></Article><MeshHeadingList>
<MeshHeading><DescriptorName UI="D006801">Humans</DescriptorName></MeshHeading></MeshHeadingList></MedlineCitation>
</PubmedArticle><PubmedArticle><MedlineCitation><PMID>12</PMID><Article><Journal><JournalIssue><PubDate>
<Year>2020</Year><Month>May</Month></PubDate></JournalIssue></Journal><ArticleTitle>No abstract</ArticleTitle>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def test_parse_pubmed():
    first, second = data.parse_articles(XML)
    assert first == {
        "pmid": "11",
        "title": "Effect of BRCA1 loss.",
        "abstract": "One. Two three.",
        "year": 1998,
        "types": ["Journal Article"],
        "mesh": ["Humans"],
    }
    assert second["year"] == 2020 and second["abstract"] == ""


def test_download_resumes(tmp_path, monkeypatch):
    calls = []

    def fake(service, params):
        calls.append(params["id"])
        return type("Answer", (), {"content": XML})

    monkeypatch.setattr(data, "ask", fake)
    assert set(data.download_articles(["11", "12", "13"], tmp_path / "a.gz")) == {"11", "12"}
    data.download_articles(["11", "12", "13"], tmp_path / "a.gz")
    assert calls == ["11,12,13", "13"]
    with gzip.open(tmp_path / "a.gz", "rt") as file:
        assert file.read().count("\n") == 4


def test_real_model_code_on_a_tiny_bert(tmp_path):
    transformers = pytest.importorskip("transformers")
    import torch

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "breast", "lung", "cancer", "therapy"]
    (tmp_path / "vocab.txt").write_text("\n".join(words))
    config = transformers.BertConfig(
        vocab_size=9, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16, num_labels=1
    )
    torch.manual_seed(0)
    for name, kind in (("e", transformers.BertModel), ("c", transformers.BertForSequenceClassification)):
        kind(config).save_pretrained(tmp_path / name)
        transformers.BertTokenizerFast(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path / name)

    texts = [("breast cancer", "therapy " * 9), ("lung", "cancer"), ("therapy", "breast")]
    encoder = Encoder(str(tmp_path / "e"), 64, "cpu")
    encoder.batch = 2
    together, alone = encoder.encode(texts), [encoder.encode([text])[0] for text in texts]
    assert np.allclose(together, alone, atol=1e-5)  # The order and the padding change nothing.
    scorer = CrossEncoder(str(tmp_path / "c"), 64, "cpu")
    scorer.batch = 2
    scores = scorer.scores("breast", ["cancer therapy lung", "lung", "breast cancer"])
    assert scores[1] == pytest.approx(scorer.scores("breast", ["lung"])[0], abs=1e-5)
    assert isinstance(pd.Series(scores).sum(), float | np.floating)

    class Card(Encoder):
        """A pretend graphics card: little memory, and sometimes wrong numbers."""

        room, error = 1, 0.0

        def _move(self, device):
            self.device = device

        def _forward(self, texts):
            if self.device == "cpu":
                return super()._forward(texts)
            if len(texts) > self.room:
                raise RuntimeError("MPS backend out of memory")
            device, self.device = self.device, "cpu"
            vectors = super()._forward(texts) + self.error
            self.device = device
            return vectors

    card = Card(str(tmp_path / "e"), 64, "mps")
    assert np.allclose(card.encode(texts), together, atol=1e-5) and (card.device, card.batch) == ("mps", 1)
    Card.room = 0
    card = Card(str(tmp_path / "e"), 64, "mps")
    assert np.allclose(card.encode(texts), together, atol=1e-5) and card.device == "cpu"
    Card.room, Card.error = 99, 1.0
    assert Card(str(tmp_path / "e"), 64, "mps").device == "cpu"


def test_the_app_opens_for_every_patient():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    for name in app.selectbox[0].options:
        app.selectbox[0].set_value(name).run()
        assert not app.exception, name


def test_best_passage():
    text = "We studied mice. Olaparib improved survival in BRCA1 patients. Side effects were mild. The end."
    assert "Olaparib improved survival" in best_passage(text, "olaparib BRCA1")
    assert best_passage("", "olaparib") == ""


class FakeEncoder:
    calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.ones((len(texts), 16))


def test_the_demo_only_asks_prepared_questions():
    prepared = demo_questions()
    for rule in RULES:
        for drug in rule["options"]:
            assert demo_topic(drug, rule["biomarker"]).sentence in prepared


def test_evidence_names_the_drug_or_stays_silent(tmp_path):
    paths = fake_study(tmp_path / "data", topics=12)
    study.tune(paths, tmp_path / "results")
    (paths.raw / "trec_articles.jsonl.gz").rename(paths.raw / "clinic_articles.jsonl.gz")
    (paths.index / "trec_articles").rename(paths.index / "clinic_articles")
    save_part(paths.index / "trec_articles", ["0"], np.zeros((1, 16)))
    encoder = FakeEncoder()
    search = EvidenceSearch(paths, tmp_path / "results/frozen.json", max_error=0.6, encoder=encoder)
    found = search.find("drug3", "GENE3")
    assert found and len(found) <= 5
    for article in found:
        assert "drug3" in search.engine.articles[article["pmid"]]["abstract"].split()
        assert article["probability"] >= search.threshold
    search.find("drug3", "GENE3")
    assert encoder.calls == 1  # The second time, the vector comes from the disk.
    assert search.find("unknowndrug") == []
    strict = EvidenceSearch(paths, tmp_path / "results/frozen.json", max_error=0.01, encoder=encoder)
    assert strict.find("drug3", "GENE3") == []
