# Shelf neighbors

[![ML checks](https://github.com/ANUJgill240/shelf-neighbors/actions/workflows/tests.yml/badge.svg)](https://github.com/ANUJgill240/shelf-neighbors/actions/workflows/tests.yml)

**Can book similarity beat a bestseller list?**

[Explore results](https://anujgill240.github.io/shelf-neighbors/) · [Training code](train.py) · [Validation checks](check.py)

Use Goodbooks-10k ratings of four stars or more within the first 500 book IDs. Reserve one random favorite per eligible reader before building item cosine similarities. Compare top-ten hit rates against popularity for up to 2,000 readers. The explorer shows single-book neighbors.

## Results

| Measure | Result |
| --- | ---: |
| Personal hit@10 | 0.2775 |
| Popular hit@10 | 0.105 |
| Readers tested | 2000 |



## Limits

A random holdout tests preference reconstruction, not future behavior. The restricted catalog favors popular books. Data by Zygmunt Zając, Goodbooks-10k, CC BY-SA 4.0. Derived recommendations retain that license.

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python train.py
python check.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. The training script checks downloaded data against recorded SHA-256 hashes. If a source changes or the download fails, place the matching file in the repository root using the filename in train.py. The browser explores precomputed results locally. No inference service is required.

## Data and attribution

- [books.csv](https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/ratings.csv)
- [titles.csv](https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv)

[Goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Anuj · Developed with assistance from OpenAI Codex.
## Local inference

Send 1–30 liked Goodbooks IDs from 1 to 500. Repeated IDs count once. The monitor flags requests without any positive similarity.

Use a trusted checkout. Joblib models can execute Python when loaded. Only use the supplied artifact from a source you trust or regenerate it with train.py. Install requirements as above. Retraining is optional.

```sh
python -m unittest -v test_api
python -m uvicorn api:app --host 127.0.0.1 --port 8105
```

Open [Swagger UI](http://127.0.0.1:8105/docs) and try POST /predict with [sample.json](sample.json). The GitHub Pages site is a separate static explorer.

## Monitoring

GET /health reports readiness. GET /metrics reports status counts, p95 latency over the last 500 requests and a warning rate over the last 100 successful predictions. An alert appears at 20% warnings with at least 20 predictions. These are demonstration thresholds. Counters are per process and reset on restart. No request bodies are stored by the monitor. Input warnings cannot establish accuracy loss without outcome labels.

GitHub Actions validates the saved evaluation results, API responses, rejection handling and alert threshold on pushes and pull requests.
