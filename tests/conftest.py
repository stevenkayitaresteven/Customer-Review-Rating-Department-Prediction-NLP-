import pytest

from review_nlp.data.generator import generate_dataset
from review_nlp.data.io import split_labels
from review_nlp.models import ReviewAnalyzer

SPEC_EXAMPLE = (
    "The product is excellent, but delivery was late and customer service took a long time to respond."
)


@pytest.fixture(scope="session")
def small_dataset():
    df = generate_dataset(1500, seed=123)
    for col in ("departments", "issues"):
        df[col] = df[col].apply(split_labels)
    return df


@pytest.fixture(scope="session")
def trained_model(small_dataset):
    return ReviewAnalyzer().fit(small_dataset)


@pytest.fixture(scope="session")
def saved_model(trained_model, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "analyzer.joblib"
    trained_model.save(path)
    return path
