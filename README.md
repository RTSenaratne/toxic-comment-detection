# Toxic Comment Classification

**Year 2, Semester 1 · Artificial Intelligence and Machine Learning · group project**

This repository records the course project and adds a separate, reproducible multi-label baseline. The goal is to classify six toxicity categories from comment text while keeping the holdout data out of vectorizer fitting.

## What is in this repository

- [`FULL_PIPELINE.ipynb`](FULL_PIPELINE.ipynb) is the supplied group-project notebook, retained as course material with saved outputs cleared.
- [`src/toxicity_model.py`](src/toxicity_model.py) is a standalone portfolio extension. It trains six one-vs-rest Linear SVM classifiers over TF-IDF features, evaluates each label on a holdout split, saves a model, and supports text predictions.
- [`train2.csv`](train2.csv) is the supplied dataset with comment text and six labels. The extra `any_toxic` column is not used by the new multi-label model.
- [`docs/method-and-reproduction.md`](docs/method-and-reproduction.md) explains the source project, the new workflow, and evaluation caveats.

The course ZIP also contained large intermediate CSV exports and Jupyter checkpoint files. Those generated artifacts are left out. The original combined notebook and the new implementation are kept distinct so the portfolio addition is easy to identify.

## Run the portfolio extension

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install dependencies and train:

```bash
python -m pip install -r requirements.txt
python -m src.toxicity_model train --data train2.csv
```

The command writes `artifacts/toxicity_model.joblib` and `artifacts/holdout_metrics.json`. To try inference after training:

```bash
python -m src.toxicity_model predict --model artifacts/toxicity_model.joblib "Example comment text"
```

Run lightweight checks with `python -m pytest`.

## Attribution and limitations

The notebook and dataset came from the supplied archive for a Year 2 Semester 1 group project. The matching group repository is [ThisulHerath/Toxic-comment-detection](https://github.com/ThisulHerath/Toxic-comment-detection). The standalone pipeline and portfolio documentation here are a separate extension. The archive did not specify member names or individual contributions, so none are inferred.

This is an academic baseline, not a moderation product. Toxicity labels are subjective, and false positives can disproportionately affect identity-related language. Review per-label precision and recall and conduct subgroup error analysis before any real-world use. The included comments can contain harmful language.
