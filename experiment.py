from pathlib import Path
import numpy as np

report = []
def result(label, number):
    assert np.isfinite(number)
    report.append(f"| {label} | {number:.4f} |")


from train import history, users, hidden, known, sim
import json
rng = np.random.default_rng(42)
# Exclude every evaluation reader from the popularity and similarity estimates.
from sklearn.metrics.pairwise import cosine_similarity
pool = history[np.setdiff1d(np.arange(history.shape[0]), users)]
counts = np.asarray(pool.sum(axis=0)).ravel()
neighbors = cosine_similarity(pool.T)
ranking = np.argsort(-counts, kind="stable")
assert len(set(ranking[:10])) == 10
for k in [0, 1, 3]:
    hits = []
    for row, target in zip(known, hidden):
        choices = np.flatnonzero(row)
        assert target not in choices
        seed = rng.choice(choices, k, replace=False)
        scores = neighbors[seed].sum(axis=0) if k else counts.copy()
        scores[seed] = -1
        top = np.argsort(-scores, kind="stable")[:10]
        assert not set(top).intersection(seed)
        hits.append(target in top)
    result(f"Hit@10 with {k} known favorites", np.mean(hits))
Path("popular.json").write_text(json.dumps((ranking[:10]+1).tolist()))
description = "The API accepts an empty book_ids list and returns ten popular books. The ranking excludes all 2,000 evaluation readers. With one or three favorites the experiment switches to item similarity, still trained without those readers."
limits = "One random favorite is the target for each reader. The fixed 500-book catalog and popularity fallback can favor bestsellers. The API keeps its existing similarity matrix for returning readers."

assert len(report) >= 2
Path("EXPERIMENT.md").write_text(
    "# Recommendations without a reading history\n\n" + description + "\n\n| Measure | Value |\n|---|---:|\n" +
    "\n".join(report) + "\n\n" + limits +
    "\n\nReproduce from the repository root with Python 3.12. Install requirements.txt and experiment-requirements.txt, then run `python experiment.py` in a clean checkout. The original API remains available.\n", encoding="utf8")
