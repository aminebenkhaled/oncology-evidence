"""From a patient file to treatment options, each with its reason and its evidence."""

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data import Paths, Topic, load_vectors, read_articles, save_part
from learn import RelevanceModel, safe_threshold
from search import QUERY_MODEL, Encoder, reciprocal_rank_fusion, tokenise
from study import Engine

ENDOCRINE = {"SERD", "oral SERD", "SERM", "aromatase inhibitor"}
CHEMOTHERAPY = {"chemotherapy", "taxane", "anthracycline"}


KNOWLEDGE = yaml.safe_load(Path(__file__).with_name("knowledge.yaml").read_text(encoding="utf8"))
DRUGS, GENES, RULES = KNOWLEDGE["drugs"], KNOWLEDGE["genes"], KNOWLEDGE["rules"]


@lru_cache
def _names():
    """Every spelling, longest first, so that "trastuzumab deruxtecan" is not read as "trastuzumab"."""
    names = {name: name for name in DRUGS}
    names |= {synonym: name for name, drug in DRUGS.items() for synonym in drug.get("synonyms", [])}
    return dict(sorted(names.items(), key=lambda pair: -len(pair[0])))


# A regimen is sometimes written with the class instead of the drug.
CLASS_WORDS = {
    r"cdk ?4/6": "CDK4/6 inhibitor",
    r"aromatase inhibitor|\bai\b": "aromatase inhibitor",
    r"\btaxane": "taxane",
    r"parp": "PARP inhibitor",
    r"chemotherapy|\bchemo\b": "chemotherapy",
    r"\bserd\b": "SERD",
}


def read_regimen(text):
    """Find the drugs and the classes in a regimen. Return also the words we could not read."""
    left, drugs, classes = text.lower(), set(), set()
    for spelling, name in _names().items():
        pattern = rf"(?<![a-z]){re.escape(spelling)}(?![a-z])"
        if re.search(pattern, left):
            drugs.add(name)
            classes.add(DRUGS[name]["class"])
            left = re.sub(pattern, " ", left)
    for pattern, name in CLASS_WORDS.items():
        if re.search(pattern, left):
            classes.add(name)
            left = re.sub(rf"(?:{pattern})(?: inhibitor)?s?", " ", left)
    if classes & ENDOCRINE:
        classes.add("endocrine therapy")
    if classes & CHEMOTHERAPY:
        classes.add("any chemotherapy")
    unknown = [word.strip() for word in re.split(r"[+,;/]| and ", left) if re.search(r"[a-z]{3}", word)]
    return drugs, classes, unknown


# -------------------- read the patient

POSITIVE = {"positive", "pos", "+", "yes", "true", "amplified", "high"}
NEGATIVE = {"negative", "neg", "-", "no", "false", "not amplified"}
ALTERED = {"mutated", "mutant", "mutation", "altered", "alteration", "deleted", "loss", "positive"}
NORMAL = {"wild type", "wildtype", "wt", "normal", "negative", "not detected", "no mutation"}


def clean(value):
    return re.sub(r"[_\s]+", " ", str(value)).strip().lower() if value is not None else ""


def read_sign(value):
    """True, False, or None when we do not know."""
    value = clean(value)
    return True if value in POSITIVE else False if value in NEGATIVE else None


def read_number(value):
    match = re.search(r"-?\d+(?:[.,]\d+)?", clean(value))
    return float(match.group().replace(",", ".")) if match else None


def read_receptor(value):
    """Laboratories also give the share of positive cells. From 1% the receptor counts as positive."""
    share = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*%", clean(value))
    return float(share.group(1).replace(",", ".")) >= 1 if share else read_sign(value)


def read_gene(value):
    """Return (altered, germline). "mutated" alone does not say whether the mutation is inherited."""
    value = clean(value)
    germline = True if "germline" in value else False if "somatic" in value else None
    word = value.replace("germline", "").replace("somatic", "").strip()
    if word in NORMAL:
        return False, False
    if word in ALTERED or (not word and germline is not None):
        return True, germline
    return None, None


def read_her2(value, ish=None):
    """Return (positive, low). Laboratories give 0 to 3+, and a second test (ISH) when the score is 2+."""
    text = clean(value)
    score = re.search(r"(?:ihc\s*)?([0-3])\s*\+?$", text)
    if "low" in text:
        return False, True
    if score is None:
        positive = read_sign(value)
        # "Negative" without a score: it may be low, we cannot tell.
        return positive, False if positive else None
    level, amplified = int(score.group(1)), read_sign(ish)
    if level == 3:
        return True, False
    if level == 2:
        return amplified, None if amplified is None else not amplified
    return False, level == 1


@dataclass
class Patient:
    name: str
    er: bool | None = None
    pgr: bool | None = None
    her2: bool | None = None
    her2_low: bool | None = None
    altered: dict = field(default_factory=dict)
    germline: dict = field(default_factory=dict)
    labs: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)
    drugs: set = field(default_factory=set)
    classes: set = field(default_factory=set)
    failed_classes: set = field(default_factory=set)
    lines: int | None = None
    history_complete: bool = True
    contraindications: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def subtype(self):
        if self.her2 is None or (self.er is None and not self.her2):
            return None
        if self.her2:
            return "her2_positive"
        if self.er:
            return "luminal"
        return {False: "triple_negative", True: "hormone_unclear", None: None}[self.pgr]


def read_patient(data):
    """Accept the messy file, return a clean patient and the list of what looked strange."""
    data = data if isinstance(data, dict) else {}
    markers = {str(name).upper().replace("-", "_"): value for name, value in (data.get("biomarkers") or {}).items()}
    patient = Patient(name=str(data.get("patient_id", "unknown")))
    patient.er = read_receptor(markers.pop("ER", None))
    patient.pgr = read_receptor(markers.pop("PGR", markers.pop("PR", None)))
    patient.her2, patient.her2_low = read_her2(markers.pop("HER2", None), markers.pop("HER2_ISH", None))

    for name in ("PD_L1_CPS", "TMB"):
        patient.labs[name.lower()] = read_number(markers.pop(name, None))
    for name, value in markers.items():
        altered, germline = read_gene(value)
        if altered is None and clean(value) not in ("", "unknown", "none", "not tested"):
            patient.warnings.append(f'{name}: "{value}" was not understood, so it counts as unknown.')
        patient.altered[name], patient.germline[name] = altered, germline
    patient.labs |= {str(name).lower(): read_number(value) for name, value in (data.get("lab_values") or {}).items()}
    patient.flags = {str(name): read_sign(value) for name, value in (data.get("history") or {}).items()}

    treatments = data.get("treatment_history")
    if treatments is None:
        patient.history_complete = False
        patient.warnings.append("The treatment history is missing.")
    else:
        patient.lines = len(treatments)
    for treatment in treatments or []:
        drugs, classes, unread = read_regimen(str(treatment.get("regimen", "")))
        patient.drugs |= drugs
        patient.classes |= classes
        if read_sign(treatment.get("progression")):
            patient.failed_classes |= classes
        if unread:
            patient.history_complete = False
            patient.warnings.append(f"Not recognised in the history: {', '.join(unread)}.")
    patient.contraindications = [clean(item) for item in data.get("contraindications") or []]

    if (data.get("diagnosis") or {}).get("stage") not in (None, "metastatic"):
        patient.warnings.append("The rules only cover metastatic disease.")
    if patient.subtype is None:
        tests = {"ER": patient.er, "PgR": patient.pgr, "HER2": patient.her2}
        wanted = [name for name, value in tests.items() if value is None and not (name == "PgR" and patient.er)]
        patient.warnings.append(f"Nothing can be proposed before this is known: {', '.join(wanted)}.")
    if patient.er is False and patient.pgr:
        patient.warnings.append("ER negative with PgR positive is unusual: check the biopsy.")
    if patient.er is False and patient.altered.get("ESR1"):
        patient.warnings.append("ESR1 is altered but ER is negative: check the biopsy.")
    return patient


# -------------------- rules with three answers: True, False, and None for "we do not know"


def all_of(values):
    """AND. One False is enough to say no, even when the rest is unknown."""
    values = list(values)
    return False if False in values else None if None in values else True


def any_of(values):
    """OR. One True is enough to say yes."""
    values = list(values)
    return True if True in values else None if None in values else False


def negate(value):
    return None if value is None else not value


def compare(value, condition):
    if value is None:
        return None
    return value < condition["below"] if "below" in condition else value >= condition["at_least"]


def check(condition, patient):
    """Return (answer, short explanation) for one condition of a rule."""
    kind = next(iter(condition))
    wanted = condition[kind]
    if kind == "subtype":
        name = {"luminal": "ER+/HER2-", "her2_positive": "HER2+", "triple_negative": "triple negative"}[wanted]
        return None if patient.subtype is None else patient.subtype == wanted, name
    if kind == "her2_low":
        return patient.her2_low, "HER2-low"
    if kind == "any_altered":
        found = [gene for gene in wanted if patient.altered.get(gene)]
        return any_of(patient.altered.get(gene) for gene in wanted), f"{' or '.join(found or wanted)} altered"
    if kind == "none_altered":
        return negate(any_of(patient.altered.get(g) for g in wanted)), f"no alteration in {', '.join(wanted)}"
    if kind in ("any_germline", "none_germline"):
        answer = any_of(all_of([patient.altered.get(g), patient.germline.get(g)]) for g in wanted)
        if kind == "none_germline":
            return negate(answer), f"no inherited mutation in {' or '.join(wanted)}"
        found = [gene for gene in wanted if patient.altered.get(gene)]
        return answer, f"inherited {' or '.join(found or wanted)} mutation"
    if kind in ("received_class", "received_drug"):
        found = wanted in (patient.classes if kind == "received_class" else patient.drugs)
        # Not finding a drug proves nothing when part of the history could not be read.
        return True if found else False if patient.history_complete else None, f"{wanted} already received"
    if kind == "prior_lines_min":
        return None if patient.lines is None else patient.lines >= wanted, "progression after a first treatment"
    if kind == "prior_lines_max":
        return None if patient.lines is None else patient.lines <= wanted, "no previous treatment at this stage"
    if kind == "lab":
        sign = f"below {condition['below']}" if "below" in condition else f"at least {condition['at_least']}"
        return compare(patient.labs.get(wanted), condition), f"{LAB_NAMES[wanted]} {sign}"
    if kind == "flag":
        return patient.flags.get(wanted), FLAG_NAMES[wanted]
    if kind == "contraindication":
        return any(wanted in item for item in patient.contraindications), f"{wanted} contraindicated"
    raise ValueError(f"Unknown condition: {kind}")


LAB_NAMES = {"hba1c": "HbA1c (%)", "lvef": "heart function, LVEF (%)", "pd_l1_cps": "PD-L1 score (CPS)"}
FLAG_NAMES = {
    "de_novo_or_late_relapse": "metastatic from the start, or relapse over 12 months after hormone therapy",
    "relapse_after_6_months": "metastatic from the start, or relapse over 6 months after treatment",
}


@dataclass
class Option:
    rule: str
    drugs: list
    partners: list
    verdict: str  # recommended, discuss or ruled out
    level: str
    grade: str
    biomarker: str
    reasons: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    against: list = field(default_factory=list)

    @property
    def title(self):
        return " + ".join([" or ".join(self.drugs), *self.partners])


def apply_rule(rule, patient):
    """Return an Option, or None when the rule is not about this patient."""
    conditions = [check(condition, patient) for condition in rule["conditions"]]
    if all_of(answer for answer, _ in conditions) is False:
        return None
    checks = [check(condition, patient) for condition in rule.get("checks", [])]
    vetoes = [check(condition, patient) for condition in rule.get("vetoes", [])]

    against = [text for answer, text in vetoes if answer] + [f"not met: {t}" for answer, t in checks if answer is False]
    options = rule["options"]
    kind = DRUGS[options[0]]["class"]
    if kind in patient.failed_classes:
        against.append(f"progression on a drug of the same class ({kind})")
    missing = [text for answer, text in [*conditions, *checks, *vetoes] if answer is None]
    return Option(
        rule=rule["id"],
        drugs=options,
        partners=rule.get("with", []),
        verdict="ruled out" if against else "discuss" if missing else "recommended",
        level=rule["level"],
        grade=rule["grade"],
        biomarker=rule["biomarker"],
        reasons=[text for answer, text in [*conditions, *checks] if answer],
        missing=missing,
        against=against,
    )


ORDER = {"recommended": 0, "discuss": 1, "ruled out": 2}


def recommend(patient):
    """Best first: verdict, then grade, then level of evidence.

    Without the subtype, every rule would be "maybe". A long list of maybes helps nobody.
    """
    if patient.subtype is None:
        return []
    options = [option for rule in RULES if (option := apply_rule(rule, patient))]
    levels = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}
    return sorted(options, key=lambda o: (ORDER[o.verdict], o.grade, levels[o.level], o.rule))


# -------------------- explain with checked facts only


def explain(option):
    """At most three sentences: the reason, the mechanism, what is missing or against."""
    sentences = []
    if option.reasons:
        sentences.append(f"Proposed because of: {'; '.join(option.reasons)}.")
    drug = DRUGS[option.drugs[0]]
    if drug["targets"]:
        gene = drug["targets"][0]
        note = GENES[gene]
        sentences.append(
            f"{option.drugs[0].capitalize()} ({drug['class']}) acts on {gene}: {note[0].lower()}{note[1:]}"
        )
    if option.against:
        sentences.append(f"Against it: {'; '.join(option.against)}.")
    elif option.missing:
        sentences.append(f"To check first: {'; '.join(option.missing)}.")
    return " ".join(sentences)


# -------------------- find the articles


def demo_topic(drug, biomarker=""):
    return Topic(0, "metastatic breast cancer", biomarker, drug)


def best_passage(abstract, query, size=2):
    """The sentences that share the most different words with the query."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", abstract.strip()) if s]
    if not sentences:
        return ""
    wanted = set(tokenise(query))
    windows = [" ".join(sentences[i : i + size]) for i in range(max(1, len(sentences) - size + 1))]
    return max(windows, key=lambda text: len(wanted & set(tokenise(text))))


class EvidenceSearch:
    """Hybrid search on the breast cancer articles, with the settings frozen on TREC 2019."""

    def __init__(self, paths=None, frozen="results/frozen.json", max_error=0.4, encoder=None):
        self.paths = paths or Paths()
        frozen = json.loads(Path(frozen).read_text())
        articles = read_articles(self.paths.raw / "clinic_articles.jsonl.gz")
        folder = self.paths.index / "clinic_articles"
        done, _ = load_vectors(folder)
        self.engine = Engine({p: a for p, a in articles.items() if p in done}, folder, **frozen["bm25"])
        self.rrf_k = frozen["rrf_k"]
        self.trust = RelevanceModel.from_dict(frozen["trust"])
        self.trust_signals = frozen["trust"]["signals"]
        self.threshold = safe_threshold(frozen["curves_2019"], max_error)
        self.encoder = encoder

    def query_vector(self, sentence):
        """Vectors are kept on disk, so the model is only loaded for a new question."""
        folder = self.paths.index / "clinic_queries"
        rows, vectors = load_vectors(folder)
        if sentence in rows:
            return vectors[rows[sentence]]
        if self.encoder is None:
            self.encoder = Encoder(QUERY_MODEL, max_length=64)
        vector = self.encoder.encode([sentence])
        save_part(folder, [sentence], vector)
        return vector[0].astype(np.float16).astype(np.float32)

    def find(self, drug, biomarker="", top=5):
        """Articles that name the drug, best first. The list is empty when nothing is good enough."""
        topic = demo_topic(drug, biomarker)
        table = self.engine.signals(topic, self.query_vector(topic.sentence))
        table["score"] = reciprocal_rank_fusion([table["bm25_raw"], table["dense_raw"]], self.rrf_k)
        table["probability"] = self.trust.probability(table[self.trust_signals].to_numpy())
        names_drug = self.engine.full.share_found(drug) == 1
        kept = table[names_drug & (table["probability"] >= self.threshold)]
        found = []
        for row in kept.sort_values(["score", "pmid"], ascending=[False, True]).head(top).itertuples():
            article = self.engine.articles[row.pmid]
            passage = best_passage(article["abstract"], topic.keywords)
            found.append(
                {
                    "pmid": row.pmid,
                    "title": article["title"],
                    "year": article["year"],
                    "trial": bool(row.trial),
                    "probability": float(row.probability),
                    "passage": passage,
                }
            )
        return found


# -------------------- what each drug acts on, checked against DGIdb

COLUMNS = ["gene_name", "drug_name", "interaction_types", "interaction_score", "evidence_score"]


def load_interactions(path):
    """One row per (drug, gene). DGIdb repeats a pair once per source."""
    table = pd.read_csv(path, sep="\t", comment="#", usecols=COLUMNS, low_memory=False)
    table["drug"] = table["drug_name"].str.lower()
    table = table[table["drug"].isin(DRUGS)].dropna(subset=["gene_name"])
    kinds = table.groupby(["drug", "gene_name"])["interaction_types"].agg(lambda k: ", ".join(sorted(set(k.dropna()))))
    scores = table.groupby(["drug", "gene_name"])[["interaction_score", "evidence_score"]].max()
    return scores.join(kinds).reset_index().rename(columns={"gene_name": "gene", "interaction_types": "kind"})


def target_ranks(interactions, score):
    """Rank of the best known target of each drug when genes are sorted by `score`."""
    ranks = {}
    for drug, genes in interactions.groupby("drug"):
        known = genes["gene"].isin(DRUGS[drug]["targets"])
        if known.any():
            ranks[drug] = int(genes[score].rank(ascending=False, method="min")[known].min())
    return pd.Series(ranks).sort_index()
