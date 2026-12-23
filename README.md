# Shelf neighbors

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
