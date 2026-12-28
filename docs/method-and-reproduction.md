# Method and reproduction notes

## Dataset and target

The included `train2.csv` has columns `id`, `comment_text`, `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`, and `any_toxic`. The notebook treats `any_toxic` as a binary target and uses comment text as the predictor. The dataset contains harmful language. Handle it as text data and avoid sharing identifiable or targeted excerpts in reports.

## Notebook workflow

The supplied notebook explores missing values and comment lengths, cleans text, removes English stopwords, applies stemming or lemmatization, creates TF-IDF features, and explores PCA. It then compares SVM-family classifiers, experiments with class resampling and grid search, and reports accuracy, precision, recall, F1 and confusion matrices. A prediction helper is included in the final code cell.

## Run it

Run from the project root so relative paths resolve:

```bash
python -m venv .venv
python -m pip install numpy pandas matplotlib seaborn scikit-learn nltk imbalanced-learn wordcloud jupyter
jupyter notebook FULL_PIPELINE.ipynb
```

Use Python 3.10 or newer as a practical choice for the listed packages. The ZIP does not include a pinned `requirements.txt`, so the original environment cannot be reproduced exactly from version constraints.

The notebook writes intermediate CSVs and NumPy arrays to its current working directory. These are generated artifacts and are not needed in Git. Large operations such as PCA, resampling and grid search may take substantial memory and time.

## Evaluation boundary

The notebook is a student experiment. It vectorizes text before its later train/test split in part of the pipeline, which can leak vocabulary information from the test portion into feature construction. Resampling and preprocessing should be performed within training folds when making a reliable generalization estimate. Some notebook sections also assume generated arrays from earlier cells. Clear outputs are not proof that the current environment ran successfully.

The project does not include a calibrated threshold, an error-analysis protocol for dialect or identity terms, or evidence of deployment. Accuracy alone is not enough for a moderation decision. Review precision and recall, inspect false positives and false negatives, and assess performance across relevant groups before considering any real-world use.

## Group attribution

The supplied archive identifies this as a toxic-comment detection project but does not provide contributor names or task ownership. This portfolio copy therefore credits the work as a group project and leaves individual contributions unspecified.
