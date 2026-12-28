# Method and reproduction notes

## Course project materials

The dataset has `id`, `comment_text`, six category labels (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`), and an `any_toxic` summary label. The supplied group notebook explores cleaning, TF-IDF, PCA, SVM classifiers, resampling, and grid search. Its sections depend on intermediate CSVs created by earlier steps, so it is retained as a record of the supplied course work.

## Independent portfolio extension

`src/toxicity_model.py` treats the task as six binary classification problems. It makes a randomized 80/20 train/test split, then fits a scikit-learn pipeline containing a word unigram/bigram TF-IDF vectorizer and a one-vs-rest collection of class-balanced Linear SVMs. Because vectorization lives inside the pipeline, vocabulary and inverse-document-frequency values are learned only from the training partition. The held-out partition is used for per-label precision, recall, F1, and positive counts.

The extension does not use `any_toxic`, stemming, stopword removal, PCA, or oversampling. This creates a simpler baseline that can be rerun and compared without relying on the notebook's generated intermediate files. Training can still require substantial RAM because of the full text corpus and up to 200,000 TF-IDF features.

## Commands

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m src.toxicity_model train --data train2.csv
python -m src.toxicity_model predict --model artifacts/toxicity_model.joblib "Example comment text"
python -m pytest
```

The training command writes a serialized model and JSON metric report under `artifacts/`. The model file is generated locally and is not committed by default. The original archive did not include pinned dependency versions for its notebook, so exact reproduction of that older environment is not guaranteed.

## Evaluation limits

The random holdout split does not guarantee equal label balance in both partitions. It gives a basic reproducible estimate, and a future study could use iterative multilabel stratification and cross-validation. The scores are not a deployment claim. Toxicity labels are subjective, class imbalance is substantial, and decisions can harm people when identity terms or dialects are misread. A responsible follow-up should inspect false positives and false negatives, assess group-specific errors, and select thresholds with a documented moderation policy.

## Attribution

The course notebook and dataset were provided in the user's archive for a Year 2 Semester 1 group project. The matching group repository is [ThisulHerath/Toxic-comment-detection](https://github.com/ThisulHerath/Toxic-comment-detection). This repository keeps that course material identifiable and adds a separate implementation. No member names or individual task ownership were included in the archive, so those details are left unspecified.
