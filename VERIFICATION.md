# Verification log

## Setup

- Date: 2026-12-11
- Machine: laptop with Intel i5-10300H and NVIDIA GTX 1650 (4 GB), Windows 11
- Python 3.11, sentence-transformers 6.3.0, pandas 3.1.2, streamlit 1.68.0
- The final measurement ran on the GPU with torch 2.14.1+cu126; the app and notebook ran on the CPU with torch 2.15.0
- Data: 6,810 books; 6,328 after removing books without a description and merging repeated editions (not committed)

## Method

`python evaluate.py`

For each query book, the 10 closest other books are taken (other editions with the same title excluded).

- **Same category:** share of the 10 that have the query book's category.
- **Same author found:** for authors with more than one book, whether at least one of the 10 is by them.

Category and author are not part of the text the model reads.

Books were split by ISBN. Three sevenths were used to choose between three free models and two text formats; the rest were used only for the final numbers.

## Choosing the model (tuning books)

| Model, text | Same category | Same author |
|---|---|---|
| OpenAI ada-002, description (first version) | 38.5% | 65.7% |
| all-mpnet-base-v2, title + description (chosen) | 35.6% | 63.9% |
| all-mpnet-base-v2, description | 35.5% | 61.3% |
| all-MiniLM-L6-v2, title + description | 31.8% | 63.5% |
| all-MiniLM-L6-v2, description | 32.7% | 57.7% |
| bge-small-en-v1.5, title + description | 32.6% | 62.8% |
| bge-small-en-v1.5, description | 31.9% | 53.3% |

## Final results (held-out books)

Same 2,887 books for both methods, 1,639 queries (938 for the author measure). The OpenAI numbers use the embeddings saved by the first version.

| Method | Same category | Same author |
|---|---|---|
| Random | 11.3% | 1.0% |
| OpenAI ada-002 | 35.8% | 68.3% |
| all-mpnet-base-v2 | 34.5% | 65.2% |

Whole catalogue (6,328 books, 3,565 queries), current method: same category 37.9%, same author 55.0%.

## Title search

200 titles each: lowercase 200/200; two letters swapped 197/197 (three samples were unchanged by the swap); start of a long title with two letters swapped 200/200.

The first version of the new search passed the first two but turned "the hobit" into "The Job", because it compared against whole titles only. It was fixed, and the third test was added for it.

Median time to get 10 recommendations: 2 ms.

## Honest limits

- Category and author are stand-ins for quality. No person rated the recommendations.
- Categories in this data are uneven; "Fiction" is by far the largest.
- The free model is slightly behind the paid one on both measures.
