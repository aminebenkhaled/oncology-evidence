# Can you trust the evidence behind a cancer treatment?

[![tests](https://github.com/aminebenkhaled/oncology-evidence/actions/workflows/tests.yml/badge.svg)](https://github.com/aminebenkhaled/oncology-evidence/actions/workflows/tests.yml)

Doctors who choose a treatment from a tumour's mutations need the right scientific articles, fast. A search engine
always returns ten results, even when none of them is good. I built one that ranks better, and that can stay silent.

**Tested once on 31 topics and 17,357 expert judgments from [TREC Precision Medicine 2020](https://trec.nist.gov/data/precmed.html) (NIST):**

- **Ranking:** a small learned ranker, trained on 40 topics, reaches an nDCG@10 of 0.565. A plain mix of keywords and
  language model reaches 0.512 (gap +0.054, p = 0.003 after correction). Keywords alone reach 0.485.
- **Silence:** I asked for at most 30% of wrong articles. The threshold, set on 2019, gave 19% in 2020, although relevant
  articles were much rarer that year (12% against 30%).

![Learned ranker against hybrid, topic by topic](figures/topics.png)

Every choice was made on the 2019 topics. The settings and [the predictions](#predictions-written-before-the-test) were
online in [the first commit](https://github.com/aminebenkhaled/oncology-evidence/commit/5aedd493f9b208547038976e29c900fc1b3a1c69)
before I opened the 2020 topics.

![The demo: one patient, the options and the evidence](figures/demo.png)

## Results

<!-- numbers -->
31 topics, 17,357 expert judgments, 12% relevant.

| 2020 topics | nDCG@10 | P@10 | R-prec | Evidence nDCG@30 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.485 | 0.523 | 0.423 | 0.574 |
| MedCPT | 0.409 | 0.471 | 0.408 | 0.536 |
| Hybrid | 0.512 | 0.542 | 0.455 | 0.566 |
| Hybrid + cross-encoder | 0.491 | 0.555 | 0.478 | 0.563 |
| Learned | 0.565 | 0.606 | 0.485 | 0.577 |

| nDCG@10 | gap | 95% interval | p (Holm) | topics won / lost | smallest visible gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| MedCPT vs BM25 | -0.077 | -0.139 to -0.013 | 0.080 | 8 / 22 | 0.095 |
| Hybrid vs BM25 | +0.026 | -0.011 to +0.064 | 0.375 | 16 / 12 | 0.057 |
| Hybrid + cross-encoder vs Hybrid | -0.021 | -0.079 to +0.029 | 0.484 | 15 / 13 | 0.081 |
| Learned vs Hybrid | +0.054 | +0.025 to +0.084 | 0.003 | 19 / 6 | 0.045 |

| promised error | observed, same year | articles shown | observed, tuned on 2019 | articles shown |
| --- | ---: | ---: | ---: | ---: |
| 10% | 6% | 1.0 | 8% | 1.3 |
| 20% | 12% | 3.2 | 8% | 3.0 |
| 30% | 21% | 4.8 | 19% | 4.6 |
| 40% | 30% | 6.5 | 32% | 6.2 |
| 50% | 39% | 8.3 | 45% | 10.0 |
<!-- /numbers -->

![Quality of each system](figures/systems.png)

The intervals above are wide because topics differ a lot from each other. The table compares systems on the same topics,
which removes that noise.

![Honesty of the probabilities and of the guarantee](figures/trust.png)

**The probabilities are wrong, yet the promise holds.** The model announces 27% of relevant articles on average, and only
12% are. It learned its odds in 2019, when good articles were more common. But among its most confident tenth, it announces
63% and experts agree on 63%. For promises up to 40%, the threshold only uses that end of the scale. With 31 topics, this
is encouraging, not a proof.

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

**What happened:**

| Prediction | Result |
| --- | --- |
| 1. Hybrid beats BM25 | Not shown. +0.026, p = 0.38. The gap was +0.074 on 2019. |
| 2. No winner between MedCPT and BM25 | No clear winner. BM25 leads by 0.077, p = 0.08. |
| 3. The cross-encoder improves the hybrid | Wrong. -0.021, p = 0.48. |
| 4. The learned ranker is not clearly better | Wrong, and it is the main result. +0.054, p = 0.003. |
| 5. The guarantee holds within a year, may fail across years | It held in both cases. |

## The demo

`streamlit run app.py` reads a patient with metastatic breast cancer, applies 16 rules rewritten from the
2026 ESMO guideline, and shows the reason and the articles for each option. Rules decide, the language model only
searches. A missing test is never read as "negative": the tool asks for it.

**This is a study project, not a medical device. Never use it to treat someone.**

## Limits

- I only rank articles that an expert graded for the topic. Scores are higher than for a search in all of PubMed, and
  cannot be compared with the official TREC results.
- 31 test topics is few. The last column of the second table gives the smallest gap the study could see.
- Staying silent counts as zero error, as in the theory. Counting only the topics with an answer, the error for a promise
  of 30% is 27%, and for a promise of 10% it is 17%.
- The ranker fails on rare pairs of drug and gene. Its six worst topics all have at most 11 relevant articles among
  about 500 to 900.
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
