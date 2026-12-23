from pathlib import Path
import csv
import hashlib
import json
import urllib.request
import zipfile

import numpy as np

out = Path('docs')
out.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def download(name, url, digest):
    path = Path(name)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected version of {name}')
    return path

download('books.csv', 'https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/ratings.csv', '1ee8a97172bd6d97147a30d9cfb3029ac240bd27ba2aa9365981c051c65113f8')
download('titles.csv', 'https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv', '4d21d0e0433128657c752e3a3d0405ac0ec11675d6c70c64cb0abf4ab1acb76a')


from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

with open("titles.csv", encoding="utf8") as f:
    titles = {int(r["book_id"]):r["title"] for r in csv.DictReader(f)}
u, b, stars = np.loadtxt("books.csv", skiprows=1, delimiter=",", dtype=int).T
keep = (b <= 500) & (stars >= 4)
history = csr_matrix((np.ones(keep.sum()), (u[keep], b[keep]-1)), shape=(u.max()+1,500))
users = rng.choice(np.flatnonzero(history.getnnz(axis=1)>=5), 2000, replace=False)
hidden = []
for user in users:
    i = rng.integers(history.indptr[user], history.indptr[user+1])
    hidden.append(history.indices[i])
    history.data[i] = 0
history.eliminate_zeros()
sim = cosine_similarity(history.T)
np.fill_diagonal(sim, 0)
known = history[users].toarray()
metrics = {}
for key, scores in [("Personal hit@10", known @ sim),
                    ("Popular hit@10", np.tile(np.asarray(history.sum(axis=0)), (len(users),1)))]:
    scores[known > 0] = -np.inf
    top = np.argsort(-scores, axis=1)[:, :10]
    metrics[key] = round(np.mean((top == np.array(hidden)[:,None]).any(axis=1)), 4)
metrics["Readers tested"] = len(users)
options = [[titles[i+1], titles[ids[0]+1], "Also similar: "+" · ".join(titles[j+1] for j in ids[1:4])]
           for i,ids in enumerate(np.argsort(-sim, axis=1))]

assert len(options) >= 2 and all(len(row) == 3 for row in options)
assert all(np.isfinite(float(v)) for v in metrics.values())
payload = dict(metrics=metrics, options=options)
(out / 'results.js').write_text('const results = ' + json.dumps(payload, allow_nan=False, default=float) + ';', encoding='utf8')
print(metrics)

# Serving artifact
import joblib
bundle = (sim.astype(np.float32), {i: titles[i] for i in range(1,501)})
example = dict(book_ids=[1,7,12])
joblib.dump(bundle, "model.joblib", compress=3)
Path("sample.json").write_text(json.dumps(example, indent=2), encoding="utf8")
