# Can you trust the evidence behind a cancer treatment?

Doctors who choose a treatment from a tumour's mutations need the right scientific articles, fast. A search engine
always returns ten results, even when none of them is good.

This project asks two questions:

1. **Which search finds the best evidence?** Keywords (BM25), a language model (MedCPT), or both together?
2. **Can the engine know when to stay silent?** I set a threshold that promises a maximum share of wrong articles, then
   check whether the promise holds.

Both answers are measured on relevance judgments made by experts for
[TREC Precision Medicine](https://trec.nist.gov/data/precmed.html) (NIST). Every choice was made on the 2019 topics. The
2020 topics were opened once, after writing [the predictions](#predictions-written-before-the-test).

## Results

<!-- numbers -->
*Run the five steps below to fill this section.*
<!-- /numbers -->

![Quality of each system](figures/systems.png)
![Honesty of the probabilities and of the guarantee](figures/trust.png)

**A side result: the score shown by DGIdb hides the real target.** For 23 breast cancer drugs, I sorted the genes by the
database's interaction score. The real target came first for only 4 drugs (median rank 6). Sorted by the evidence score,
it came first for 17 drugs. The displayed score rewards genes with few known drugs, so famous targets sink.

![Rank of the real target of each drug](figures/targets.png)

## Method

| Step | What I do | Where |
| --- | --- | --- |
| Keywords | BM25 written from scratch on a sparse matrix | `search.py` |
| Meaning | MedCPT, a BERT trained by the NLM on PubMed searches | `search.py` |
| Fusion | Reciprocal rank fusion, then a cross-encoder on the first 100 articles | `search.py` |
| Learning to rank | Pairwise loss with its gradient written out, tuned by cross-validation on whole topics | `learn.py` |
| Tests | Paired sign-flip test, Holm correction, bootstrap over topics, smallest visible gap | `measure.py` |
| Trust | Calibrated probabilities and conformal risk control | `learn.py` |

**The topic is the unit, not the article.** Articles of one topic are not independent, so folds, intervals and tests
always work on whole topics.

**The guarantee.** For each threshold, I compute the share of wrong articles among those shown, topic by topic. Conformal
risk control picks the lowest threshold whose corrected average stays under the promise. The promise only holds if new
topics look like the calibration topics. I test it twice: between topics of the same year, and from 2019 to 2020.

## Predictions, written before the test

The main measure is nDCG@10. Four comparisons are planned, and Holm's method corrects for them.

1. **Hybrid beats BM25.** The two engines make different mistakes.
2. **MedCPT against BM25: no winner predicted.** Gene and drug names favour exact words. Paraphrases favour MedCPT.
3. **The cross-encoder improves the hybrid ranking.** It reads the query and the article together.
4. **The learned ranker is not clearly better than the hybrid.** Forty training topics is very little.
5. **The error guarantee holds between topics of the same year.** It may fail from 2019 to 2020, because the
   2019 topics do not name a treatment. The theory needs topics drawn in the same way.

## The demo

`streamlit run app.py` reads a patient with metastatic breast cancer, applies 15 rules rewritten from the
2026 ESMO guideline, and shows the reason and the articles for each option. Rules decide, the language model only
searches. A missing test is never read as "negative": the tool asks for it.

**This is a study project, not a medical device. Never use it to treat someone.**

## Limits

- I only rank articles that an expert graded for the topic. Scores are higher than for a search in all of PubMed, and
  cannot be compared with the official TREC results.
- 31 test topics is few. The last column of the second table gives the smallest gap the study could see.
- Each article was graded by one person, so the grades contain errors I cannot measure.
- In the demo, the threshold comes from TREC topics on many cancers. The guarantee is not proven for these articles.
- The rules are a summary of a guideline, written by a student. They are not complete.

## Run it

Python 3.10 to 3.12.

```bash
pip install -r requirements.txt
python -m pytest
python run.py download    # 1. judgments, articles, DGIdb
python run.py encode      # 2. vectors: slow without a graphics card, can be stopped and restarted
python run.py tune        # 3. every choice, on 2019
python run.py test        # 4. the 2020 topics, once
python run.py targets     # which DGIdb score finds the real target?
python run.py report      # 5. figures and numbers of this page
```

| File | What it does |
| --- | --- |
| `run.py` | Runs each step |
| `data.py` | Downloads and reads the data |
| `search.py` | BM25, MedCPT, fusion |
| `learn.py` | Learned ranking, probabilities, threshold with a guarantee |
| `measure.py` | Quality measures and statistical tests |
| `study.py` | Tunes on 2019, tests on 2020 |
| `clinic.py`, `knowledge.yaml` | The demo: patient, rules, explanation |
| `app.py`, `patients.json` | Its interface, and six invented patients |
| `tests.py` | All the checks |

The articles are not in the repository: abstracts belong to their publishers. `run.py` downloads them from PubMed.

## Sources

- Roberts et al., *Overview of the TREC 2020 Precision Medicine Track*, NIST.
- Jin et al., *MedCPT*, Bioinformatics, 2023.
- Angelopoulos et al., *Conformal Risk Control*, 2022.
- de Azambuja et al., *Metastatic breast cancer: ESMO Clinical Practice Guideline*, 2026.
- [DGIdb](https://dgidb.org), version 2026-10.

The idea comes from a one-week team project at CentraleSupélec. This version is written from scratch, with a different
question, other data and new code.
