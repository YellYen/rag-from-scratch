"""Stage 7b: BM25 keyword search, from scratch.

BM25 is the classic search-engine ranking formula (used by Elasticsearch,
Lucene, ...). It ignores meaning completely and scores chunks by WORDS:

  - a chunk scores higher when it contains the query's words, and more often
    (term frequency, with diminishing returns controlled by k1)
  - RARE words count much more than common ones (inverse document frequency):
    "0215" appears in one chunk, so matching it is a strong signal;
    "northwind" appears everywhere, so matching it is nearly worthless
  - long chunks are penalised a bit, so they don't win just by containing
    more words (length normalisation, controlled by b)

That makes it strong exactly where embeddings are weak: codes, numbers, names,
rare terms. And weak where embeddings are strong: synonyms and paraphrases
("vacation" will never match "PTO").
"""
import math
import re
from collections import Counter

import numpy as np

# Very common words carry no signal; dropping them keeps short queries focused.
STOPWORDS = set("""a an and are as at be by can do does for from get how i in is it
its me my of on or so that the this to was what when where which who why will with
you your we our""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase, split on anything that isn't a letter or digit, drop stopwords.
    "NW-TNT-0215" -> ["nw", "tnt", "0215"]"""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in documents]
        self.tf = [Counter(toks) for toks in self.doc_tokens]        # term counts per chunk
        self.doc_len = np.array([len(t) for t in self.doc_tokens])
        self.avg_len = self.doc_len.mean()
        n = len(documents)
        df = Counter(term for toks in self.doc_tokens for term in set(toks))  # chunks containing term
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of the query against every chunk (0 = no shared words)."""
        result = np.zeros(len(self.tf))
        for term in tokenize(query):
            if term not in self.idf:
                continue                                   # word appears nowhere
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if f:
                    norm = 1 - self.b + self.b * self.doc_len[i] / self.avg_len
                    result[i] += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * norm)
        return result
