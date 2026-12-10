"""Measure the recommendations.

There is no list of "correct" recommendations, so two things the model never sees are used:
  category  - how many of the 10 suggestions share the book's category
  author    - when the author has other books, whether at least one is suggested

    python evaluate.py
    python evaluate.py --openai-embeddings book_embeddings.csv   # compare with the first version
"""

import argparse
import random
import statistics
import time

import numpy as np
import pandas as pd

import recommender


def score(vectors, books, queries):
    titles = books.title.str.lower().str.strip().to_numpy()
    authors = books.authors.str.split(";").str[0].to_numpy()
    categories = books.categories.to_numpy()
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    category, author = [], []
    for q in queries:
        similarity = vectors @ vectors[q]
        similarity[titles == titles[q]] = -9  # other editions of the same book do not count
        top = np.argsort(-similarity)[:10]
        if categories[q]:
            category.append(np.mean(categories[top] == categories[q]))
        if authors[q] and ((authors == authors[q]) & (titles != titles[q])).any():
            author.append((authors[top] == authors[q]).any())
    return 100 * np.mean(category), 100 * np.mean(author), len(category), len(author)


def held_out(books):
    """Books not used to choose the model (the choice used isbn13 % 7 < 3)."""
    return np.arange(len(books))[books.isbn13.to_numpy() % 7 >= 3]


def show(label, result):
    print(f"  {label:34s} same category {result[0]:5.1f}%   same author found {result[1]:5.1f}%")


def compare_with_openai(engine, path):
    old = pd.read_csv(path)
    old = old.dropna(subset=["title", "description"]).fillna({"authors": "", "categories": ""})
    key = old.title.str.lower().str.strip() + "|" + old.authors.str.split(";").str[0].str.lower()
    old = old[~key.duplicated()].reset_index(drop=True)
    openai = np.array([np.fromstring(s.strip("[]"), sep=",", dtype=np.float32) for s in old.embedding])
    local = engine.model.encode(recommender.book_texts(old), normalize_embeddings=True)
    queries = held_out(old)
    result = score(openai, old, queries)
    print(f"\nSame {len(old)} books, {len(queries)} held-out queries "
          f"({result[2]} with a category, {result[3]} whose author has other books)")
    show("Random suggestions", score(np.random.default_rng(0).normal(size=(len(old), 64)), old, queries))
    show("First version (OpenAI ada-002)", result)
    show("Current (local, free)", score(local, old, queries))


def check_title_search(engine, count=200):
    titles = [t for t in dict.fromkeys(engine.titles) if len(t) >= 8]
    sample = random.Random(0).sample(titles, count)
    typo = lambda t: t[: len(t) // 2] + t[len(t) // 2 + 1] + t[len(t) // 2] + t[len(t) // 2 + 2:]
    found = lambda query, title: any(engine.titles[i] == title for i in engine.find(query))
    print(f"\nFinding a book by typed title ({count} titles, correct book in the top 5)")
    print(f"  all lowercase          {sum(found(t, t) for t in sample)}/{count}")
    print(f"  with two letters swapped {sum(found(typo(t), t) for t in sample if typo(t) != t)}/"
          f"{sum(typo(t) != t for t in sample)}")

    # Harder: only the start of a long title ("the hobbit" for "The Hobbit, Or, There and Back Again"), mistyped.
    starts = [t.split(":")[0].split(",")[0].strip() for t in titles if ":" in t or "," in t]
    starts = [s for s in dict.fromkeys(starts) if len(s) >= 8 and typo(s) != s]
    short = random.Random(2).sample(starts, count)
    hits = sum(any(engine.titles[i].startswith(s) or s in engine.titles[i] for i in engine.find(typo(s))) for s in short)
    print(f"  start of a long title, mistyped {hits}/{count}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--openai-embeddings", help="book_embeddings.csv made by the first version")
    args = parser.parse_args()

    engine = recommender.Recommender()
    books = engine.books
    print(f"Model: {recommender.MODEL} | catalogue: {len(books)} books")

    queries = held_out(books)
    print(f"\nWhole catalogue, {len(queries)} held-out queries")
    show("Current (local, free)", score(engine.vectors, books, queries))

    if args.openai_embeddings:
        compare_with_openai(engine, args.openai_embeddings)

    check_title_search(engine)

    times = []
    for position in random.Random(1).sample(range(len(books)), 100):
        start = time.perf_counter()
        engine.recommend(position)
        times.append(time.perf_counter() - start)
    print(f"\nMedian time for 10 recommendations: {1000 * statistics.median(times):.0f} ms")


if __name__ == "__main__":
    main()
