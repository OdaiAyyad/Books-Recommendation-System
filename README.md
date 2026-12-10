# Books Recommendation System

Type a book you liked, even with a spelling mistake, and get books like it. Or describe what you are in the mood for.

![The app answering a search for "the hobit" with books related to The Hobbit](docs/demo.png)

## Results

There is no list of "correct" recommendations, so quality is measured with two things the model never sees: whether suggestions share the book's **category**, and whether they include another book by the **same author**.

On 1,639 books not used to choose the model:

| Method | Same category | Same author found |
|---|---|---|
| Random suggestions | 11.3% | 1.0% |
| First version (OpenAI `ada-002`, paid) | 35.8% | 68.3% |
| Current (`all-mpnet-base-v2`, free, runs on your computer) | 34.5% | 65.2% |

The free model comes close to the paid one, and is slightly behind it.

| Finding a book by what you type | Result |
|---|---|
| Title in lowercase | 200 / 200 |
| Title with two letters swapped | 197 / 197 |
| Start of a long title, misspelled | 200 / 200 |

Full log and limits: [VERIFICATION.md](VERIFICATION.md).

## How it works

1. Each book's title and description is turned into a list of numbers (an embedding) that captures its meaning. This is done once and saved.
2. When you pick a book, the books with the closest numbers are suggested.
3. A typed title is matched exactly, then partly, then by close spelling.

## What changed from the first version

- It needed a paid OpenAI key, and the data file was not mentioned anywhere.
- It kept only the 3,000 highest rated books. Now all 6,328 usable books are searchable.
- The title had to match exactly, so `the hobbit` found nothing.
- The first suggestion was the book you had typed.

## Run it

Needs Python 3.11.

```bash
pip install -r requirements.txt
```

1. Download [7k Books with Metadata](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata) and save the CSV as `data/books_dataset.csv`.
2. Start the app:

```bash
streamlit run app.py
```

The first start processes every book: under 3 minutes with an NVIDIA GTX 1650, and much longer (over 15 minutes) on a laptop processor alone. After that it starts quickly.

Or open [Books_Recommendations_System.ipynb](Books_Recommendations_System.ipynb). To repeat the measurements: `python evaluate.py`

## Limits

- Suggestions come from descriptions only, not from what other readers liked.
- Different editions with different titles are treated as different books, so you may be offered another edition of the same one.
- English descriptions only.
- Books without a description are left out.
