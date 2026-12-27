# Recommendations without a reading history

The API accepts an empty book_ids list and returns ten popular books. The ranking excludes all 2,000 evaluation readers. With one or three favorites the experiment switches to item similarity, still trained without those readers.

| Measure | Value |
|---|---:|
| Hit@10 with 0 known favorites | 0.0820 |
| Hit@10 with 1 known favorites | 0.1200 |
| Hit@10 with 3 known favorites | 0.1735 |

One random favorite is the target for each reader. The fixed 500-book catalog and popularity fallback can favor bestsellers. The API keeps its existing similarity matrix for returning readers.

Reproduce from the repository root with Python 3.12. Install requirements.txt and experiment-requirements.txt, then run `python experiment.py` in a clean checkout. The original API remains available.
