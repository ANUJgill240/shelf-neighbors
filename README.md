# What should I read after The Hunger Games?

The first suggestion is Catching Fire. A reasonable answer, but how much does it tell us about the recommender?

[Try a book from the catalog](https://anujgill240.github.io/shelf-neighbors/) · [Training code](train.py) · [API tests](test_api.py)

Pick *The Hunger Games* in the demo and you’ll see *Catching Fire* and *Mockingjay*. A reader who wants the next book in a series might be happy with that. Someone looking for a new author might prefer *Divergent*, a little further down the list.

## Can it recover a book someone already liked?

I hid one favorite from each of 2,000 readers before calculating cosine similarity between books. Then I gave each reader ten recommendations based on their remaining favorites.

- **555 readers** got their hidden book back with personalized recommendations.
- **210 readers** got it back with a popularity ranking.

The demo shows neighbors of a single title. The evaluation used each person’s reading history. I counted four- and five-star ratings as favorites and limited the catalog to the first 500 Goodbooks IDs.

A useful follow-up would be to exclude books in the same series and measure how much of the 27.75% hit rate survives. A random holdout also leaves open the question of what someone will actually read next.

[![ML checks](https://github.com/ANUJgill240/shelf-neighbors/actions/workflows/tests.yml/badge.svg)](https://github.com/ANUJgill240/shelf-neighbors/actions/workflows/tests.yml)

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python train.py
python check.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. The training script checks downloaded data against recorded SHA-256 hashes. If a source changes or the download fails, place the matching file in the repository root using the filename in train.py. The browser explores precomputed results locally. No inference service is required.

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

## Data and attribution

- [books.csv](https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/ratings.csv)
- [titles.csv](https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv)

[Goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Anuj · Developed with assistance from OpenAI Codex.

## Further analysis

[Recommendations without a reading history](EXPERIMENT.md) · [Reproduce the experiment](experiment.py)
