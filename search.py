"""Search by words (BM25), by meaning (MedCPT), and combine both."""

import copy
import re
from array import array
from collections import Counter

import numpy as np
from scipy import sparse
from scipy.stats import rankdata

# -------------------- words

# One spelling per idea. The order matters: longer forms first.
SPELLINGS = [
    (r"\bt[- ]?dxd\b", "trastuzumab deruxtecan"),
    (r"\b(?:her[- ]?2(?:/neu)?|erbb2)\b", "erbb2"),
    (r"\b(?:non[- ]small[- ]cell)\b", "nonsmallcell"),
    (r"\bnsclc\b", "nonsmallcell lung cancer"),
    (r"\bcarcinomas?\b|\btumou?rs?\b|\bneoplasms?\b", "cancer"),
    (r"\bpd[- ]l1\b", "pdl1"),
]
SPELLINGS = [(re.compile(pattern), new) for pattern, new in SPELLINGS]

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the these this to was we were "
    "which with who not than after".split()
)


def normalise(text):
    text = text.lower()
    for pattern, new in SPELLINGS:
        text = pattern.sub(new, text)
    return text


def tokenise(text):
    """Keep letters and digits together, so PIK3CA and V600E survive."""
    return [word for word in re.findall(r"[a-z0-9]+", normalise(text)) if word not in STOPWORDS]


# -------------------- BM25


class BM25:
    """Score every article for a query.

    score(q, d) = sum over words w of  IDF(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

    Everything except the query is known in advance, so the weights are stored once, in a matrix
    with one row per article and one column per word. A query is then a sum of a few columns.
    """

    def __init__(self, texts, k1=1.5, b=0.75):
        self.vocabulary = {}
        starts, columns, counts = array("q", [0]), array("i"), array("f")
        for text in texts:
            for word, count in Counter(tokenise(text)).items():
                columns.append(self.vocabulary.setdefault(word, len(self.vocabulary)))
                counts.append(count)
            starts.append(len(columns))
        shape = (len(starts) - 1, len(self.vocabulary))
        self.counts = sparse.csr_matrix((counts, columns, starts), shape=shape, dtype=np.float64)
        n_with_word = np.bincount(self.counts.indices, minlength=shape[1])
        self.idf = np.log((shape[0] - n_with_word + 0.5) / (n_with_word + 0.5) + 1)
        self._weigh(k1, b)

    def _weigh(self, k1, b):
        self.k1, self.b = k1, b
        lengths = np.asarray(self.counts.sum(axis=1)).ravel()
        length_part = k1 * (1 - b + b * lengths / max(lengths.mean(), 1e-9))
        tf = self.counts.data
        row_of_value = np.repeat(np.arange(len(lengths)), np.diff(self.counts.indptr))
        weights = self.counts.copy()
        weights.data = self.idf[self.counts.indices] * tf * (k1 + 1) / (tf + length_part[row_of_value])
        self.weights = weights.tocsc()

    def tuned(self, k1, b):
        """The same articles with other settings, without counting the words again."""
        other = copy.copy(self)
        other._weigh(k1, b)
        return other

    def _columns(self, words):
        return [self.vocabulary[word] for word in words if word in self.vocabulary]

    def scores(self, query):
        return np.asarray(self.weights[:, self._columns(tokenise(query))].sum(axis=1)).ravel()

    def best_possible(self, query):
        """The ceiling no article can reach. Dividing by it makes two queries comparable.

        A word that is in no article still counts, with the IDF of a word seen zero times.
        """
        unseen = np.log((self.weights.shape[0] + 0.5) / 0.5 + 1)
        idf = [self.idf[self.vocabulary[w]] if w in self.vocabulary else unseen for w in tokenise(query)]
        return (self.k1 + 1) * sum(idf)

    def share_found(self, text):
        """For each article, which part of these words it contains (0 to 1)."""
        words = set(tokenise(text))
        if not words:
            return np.zeros(self.weights.shape[0])
        return (self.weights[:, self._columns(words)] > 0).sum(axis=1).A1 / len(words)


# -------------------- MedCPT: a BERT family trained by the NLM on 255 million PubMed searches

QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"
CROSS_MODEL = "ncbi/MedCPT-Cross-Encoder"


def best_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Reader:
    """What the two models share: read texts by small groups, on the graphics card when it can be trusted."""

    SAMPLE = ["PIK3CA mutation in breast cancer", "Alpelisib and fulvestrant after an aromatase inhibitor. " * 12]

    def __init__(self, loader, name, max_length, device, batch=8):
        import torch
        from transformers import AutoTokenizer

        self.torch, self.max_length, self.batch = torch, max_length, batch
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = loader.from_pretrained(name).eval()
        self._move("cpu")
        device = device or best_device()
        if device != "cpu":
            # Some old graphics cards compute wrong numbers without any error, so we check on two texts first.
            expected = self._run(self.SAMPLE)
            self._move(device)
            gap = np.linalg.norm(self._run(self.SAMPLE) - expected) / np.linalg.norm(expected)
            if not gap < 0.01:
                print(f"  {device} gives wrong numbers (gap {gap:.1%}), using the processor")
                self._move("cpu")

    def _move(self, device):
        self.device = device
        self.model.to(device)

    def _read(self, output):
        raise NotImplementedError

    def _forward(self, texts):
        # Few different lengths: a Mac graphics card keeps some memory for each new one.
        tokens = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            pad_to_multiple_of=64,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            return self._read(self.model(**tokens)).float().cpu().numpy()

    def _run(self, texts):
        """Similar lengths go together: less padding. When memory is short, the groups get smaller."""
        sizes = [len(text) if isinstance(text, str) else sum(map(len, text)) for text in texts]
        order, results, start = np.argsort(sizes, kind="stable"), [], 0
        while start < len(texts):
            rows = order[start : start + self.batch]
            try:
                results.append(self._forward([texts[row] for row in rows]))
                start += len(rows)
                continue
            except RuntimeError as error:
                if "out of memory" not in str(error) or self.device == "cpu":
                    raise
            if self.batch > 1:
                self.batch //= 2
                print(f"\n  not enough graphics memory, now {self.batch} texts at a time")
            else:
                print("\n  not enough graphics memory, using the processor")
                self._move("cpu")
            if self.torch.backends.mps.is_available():
                self.torch.mps.empty_cache()
        return np.concatenate(results)[np.argsort(order)]


class Encoder(Reader):
    """Text in, vector of 768 numbers out. The vector is the last state of the [CLS] token."""

    def __init__(self, name, max_length, device=None):
        from transformers import AutoModel

        super().__init__(AutoModel, name, max_length, device)

    def _read(self, output):
        return output.last_hidden_state[:, 0]

    def encode(self, texts):
        """`texts` holds strings, or (title, abstract) pairs."""
        return self._run([text if isinstance(text, str) else list(text) for text in texts])


class CrossEncoder(Reader):
    """Reads the query and the article together. Slower, so only for the best candidates."""

    def __init__(self, name=CROSS_MODEL, max_length=512, device=None):
        from transformers import AutoModelForSequenceClassification

        super().__init__(AutoModelForSequenceClassification, name, max_length, device)

    def _read(self, output):
        return output.logits.squeeze(-1)

    def scores(self, query, texts):
        return self._run([[query, text] for text in texts])


# -------------------- combine rankings


def reciprocal_rank_fusion(score_lists, k=60):
    """Each engine gives 1 / (k + rank) points. Only ranks count, so scales never clash."""
    return sum(1 / (k + rankdata(-np.asarray(scores), method="average")) for scores in score_lists)


def standardise(scores):
    """Mean 0, spread 1, inside one topic."""
    scores = np.asarray(scores, dtype=float)
    spread = scores.std()
    return (scores - scores.mean()) / spread if spread > 0 else np.zeros_like(scores)
