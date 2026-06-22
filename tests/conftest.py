import pytest

from sentinel.data.generator import generate_dataset
from sentinel.detection.pipeline import DetectionPipeline


@pytest.fixture(scope="session")
def dataset():
    return generate_dataset(seed=42, n_accounts=200, n_days=20)


@pytest.fixture(scope="session")
def detection(dataset):
    accounts, txns = dataset
    return DetectionPipeline(seed=42).run(accounts, txns)
