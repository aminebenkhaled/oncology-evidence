"""The demo: one patient, the options, the reasons and the evidence."""

import json
from pathlib import Path

import streamlit as st

from clinic import DRUGS, GENES, EvidenceSearch, explain, read_patient, recommend
from data import Paths

ROOT = Path(__file__).resolve().parent
COLORS = {"recommended": "green", "discuss": "orange", "ruled out": "red"}
SUBTYPES = {
    "luminal": "ER+/HER2-",
    "her2_positive": "HER2+",
    "triple_negative": "Triple negative",
    "hormone_unclear": "Hormone receptors unclear",
    None: "Unknown subtype",
}


@st.cache_resource(show_spinner="Loading the articles")
def load_search(max_error):
    index = ROOT / "data/index/clinic_articles"
    if not (ROOT / "results/frozen.json").exists() or not list(index.glob("part-*.npz")):
        return None
    return EvidenceSearch(Paths(ROOT / "data"), ROOT / "results/frozen.json", max_error)


def choose_patient():
    patients = {p["patient_id"]: p for p in json.loads((ROOT / "patients.json").read_text(encoding="utf8"))}
    uploaded = st.sidebar.file_uploader("Your own patient file (JSON)", type="json")
    name = st.sidebar.selectbox("Or an invented patient", patients)
    if uploaded is None:
        return patients[name]
    try:
        return json.loads(uploaded.getvalue())
    except ValueError:
        st.error("This file is not valid JSON.")
        st.stop()


def show_patient(patient):
    st.header(SUBTYPES[patient.subtype])
    altered = [gene for gene, value in patient.altered.items() if value]
    left, middle, right = st.columns(3)
    left.metric("Previous treatments", "unknown" if patient.lines is None else patient.lines)
    middle.metric("Altered genes", ", ".join(altered) or "none found")
    right.metric("HER2-low", {True: "yes", False: "no", None: "unknown"}[patient.her2_low])
    for warning in patient.warnings:
        st.warning(warning)


def show_evidence(option, search):
    if search is None:
        st.caption("Articles are not indexed yet: run the first three steps of run.py.")
        return
    for drug in option.drugs:
        found = search.find(drug, option.biomarker)
        st.markdown(f"**Evidence for {drug}**")
        if not found:
            st.info("No article passes the quality threshold. The tool prefers to say so.")
        for article in found:
            kind = "clinical trial" if article["trial"] else "article"
            link = f"https://pubmed.ncbi.nlm.nih.gov/{article['pmid']}/"
            st.markdown(
                f"[{article['title']}]({link})  \n{kind}, {article['year']}, "
                f"estimated chance of being relevant: {article['probability']:.0%}"
            )
            st.caption(article["passage"])


def main():
    st.set_page_config(page_title="Oncology evidence", layout="wide")
    st.title("Treatment options and their evidence")
    st.caption("Study project on metastatic breast cancer. Not a medical device: never use it to treat someone.")
    patient = read_patient(choose_patient())
    error = st.sidebar.slider("Accepted share of wrong articles", 0.1, 0.6, 0.4, 0.05)
    search = load_search(error)
    show_patient(patient)

    options = recommend(patient)
    if not options:
        st.info("No rule applies to this file. This does not mean that no treatment exists.")
    for option in options:
        with st.container(border=True):
            st.subheader(option.title)
            source = f"ESMO 2026 [{option.level}, {option.grade}]"
            st.markdown(f":{COLORS[option.verdict]}-background[{option.verdict.upper()}] {source}")
            st.write(explain(option))
            genes = [gene for drug in option.drugs for gene in DRUGS[drug]["targets"]]
            with st.expander("Targets and articles"):
                for gene in dict.fromkeys(genes):
                    st.markdown(f"**{gene}**: {GENES[gene]}")
                show_evidence(option, search)


main()
