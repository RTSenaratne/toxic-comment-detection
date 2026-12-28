# Toxic Comment Detection

**Year 2 · Semester 1 · Artificial Intelligence and Machine Learning · Group project**

This project explores whether a machine-learning model can identify toxic comments from text. Its notebook builds a staged natural-language-processing workflow, compares support-vector classifiers, and reports classification metrics. It is an academic group project, and this portfolio repository keeps the group context clear.

## Project materials

- [`FULL_PIPELINE.ipynb`](FULL_PIPELINE.ipynb) contains the exploratory analysis, text preparation and model experiments. Notebook outputs were cleared so a fresh run does not present old results as a current execution.
- [`train2.csv`](train2.csv) is the provided input dataset. It contains comment text and six toxicity labels, plus the derived `any_toxic` target.
- [`docs/method-and-reproduction.md`](docs/method-and-reproduction.md) describes the workflow, setup, limitations and reproducibility requirements.

The supplied ZIP also contained large intermediate CSV exports and Jupyter checkpoint files. They are excluded because the notebook regenerates those intermediate files and they add roughly 174 MB of duplicate data.

## Quick start

The notebook expects `train2.csv` beside it. Create a Python environment and install the libraries used by the notebook:

```bash
python -m venv .venv
```

Activate the environment, then install:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn nltk imbalanced-learn wordcloud
```

Open the notebook in Jupyter and run cells in order. NLTK resources are downloaded by notebook cells as needed. Details and known limitations are in the [method guide](docs/method-and-reproduction.md).

## Portfolio note

This is a group-project record from Year 2 Semester 1. No individual teammate names or module allocations were present in the supplied archive, so this repository does not invent them. Model performance should be interpreted as an educational experiment, not as evidence of a deployable moderation system.
