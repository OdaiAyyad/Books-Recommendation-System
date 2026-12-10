"""Recommend books whose descriptions mean something similar."""

import difflib
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = os.getenv("EMBEDDING_MODEL", "all-mpnet-base-v2")
DATA_FILE = Path(os.getenv("BOOKS_CSV", Path(__file__).parent / "data" / "books_dataset.csv"))


def load_books(path=DATA_FILE):
    """Every book that has a description, with repeated editions merged into one."""
    books = pd.read_csv(path)
    books = books.dropna(subset=["title", "description"])
    books = books.fillna({"authors": "", "categories": ""})
    key = books.title.str.lower().str.strip() + "|" + books.authors.str.split(";").str[0].str.lower()
    # Keep the edition with the longest description.
    books = books.assign(key=key, length=books.description.str.len())
    books = books.sort_values("length", ascending=False).drop_duplicates("key").sort_index()
    return books.drop(columns=["key", "length"]).reset_index(drop=True)


def book_texts(books):
    return (books.title + ". " + books.description).tolist()


class Recommender:
    def __init__(self, path=DATA_FILE, model_name=MODEL):
        self.books = load_books(path)
        self.titles = self.books.title.str.lower().str.strip().to_numpy()
        self.model = SentenceTransformer(model_name)  # uses a graphics card if there is one
        self.vectors = self._load_or_embed(Path(path).parent, model_name)

    def _load_or_embed(self, folder, model_name):
        """Embedding takes minutes, so it is done once and saved next to the data."""
        texts = book_texts(self.books)
        fingerprint = hashlib.sha256((model_name + "".join(texts)).encode()).hexdigest()[:16]
        cache = folder / f"embeddings-{fingerprint}.npy"
        if cache.exists():
            return np.load(cache)
        print(f"Embedding {len(texts)} books (first run only)...")
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        np.save(cache, vectors)
        return vectors

    def find(self, query, limit=5):
        """Positions of books matching a typed title: exact, then partial, then close spelling."""
        query = query.lower().strip()
        if not query:
            return []
        # Prefer higher rated books when several match.
        rating = self.books.average_rating.fillna(0).to_numpy()
        ranked = lambda found: sorted(found, key=lambda i: -rating[i])

        exact = [i for i, title in enumerate(self.titles) if title == query]
        partial = [i for i, title in enumerate(self.titles) if query in title and title != query]
        # Shorter titles first: "the hobbit" should come before a study guide about it.
        matches = ranked(exact) + sorted(partial, key=lambda i: (len(self.titles[i]), -rating[i]))
        return (matches or self._misspelled(query, rating))[:limit]

    def _misspelled(self, query, rating, cutoff=0.8):
        """Titles that nearly match, comparing against the whole title and against its beginning."""
        matcher = difflib.SequenceMatcher(autojunk=False)
        matcher.set_seq2(query)
        found = []
        for i, title in enumerate(self.titles):
            best = 0
            for part in {title, title[: len(query)], title[: len(query) + 1]}:
                matcher.set_seq1(part)
                if matcher.real_quick_ratio() >= cutoff and matcher.quick_ratio() >= cutoff:
                    best = max(best, matcher.ratio())
            if best >= cutoff:
                found.append((-best, len(title), -rating[i], i))
        return [i for *_, i in sorted(found)]

    def _closest(self, vector, k, skip_title=None):
        scores = self.vectors @ vector
        results, seen = [], {skip_title}
        for i in np.argsort(-scores):
            if self.titles[i] in seen:
                continue
            seen.add(self.titles[i])
            results.append((int(i), float(scores[i])))
            if len(results) == k:
                break
        return self.books.iloc[[i for i, _ in results]].assign(similarity=[s for _, s in results])

    def recommend(self, position, k=10):
        """Books similar to the one at this position, never the book itself."""
        return self._closest(self.vectors[position], k, skip_title=self.titles[position])

    def search(self, description, k=10):
        """Books matching a description written in your own words."""
        return self._closest(self.model.encode(description, normalize_embeddings=True), k)
