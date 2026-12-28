import pandas as pd
import pytest

from src.toxicity_model import LABELS, build_model, load_dataset


def test_loader_returns_six_binary_targets(tmp_path):
    data = {"comment_text": ["sample", "another"]}
    data.update({label: [0, 1] for label in LABELS})
    path = tmp_path / "tiny.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    comments, targets = load_dataset(path)

    assert comments.tolist() == ["sample", "another"]
    assert tuple(targets.columns) == LABELS
    assert targets.shape == (2, 6)


def test_loader_rejects_missing_target_column(tmp_path):
    path = tmp_path / "missing.csv"
    pd.DataFrame({"comment_text": ["sample"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_vectorizer_is_inside_fit_pipeline():
    model = build_model()

    assert [name for name, _ in model.steps] == ["tfidf", "labels"]


def test_pipeline_fits_and_predicts_multiple_labels():
    comments = ["calm ordinary words", "harmful phrase here"] * 10
    targets = pd.DataFrame(
        {label: [(row + index) % 2 for row in range(20)] for index, label in enumerate(LABELS)}
    )
    model = build_model()

    model.fit(comments, targets)
    predictions = model.predict(["calm ordinary words"])

    assert predictions.shape == (1, len(LABELS))
