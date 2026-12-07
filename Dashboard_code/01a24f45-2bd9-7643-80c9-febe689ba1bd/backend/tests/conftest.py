from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.main import create_app
from backend.app.logpulse.repository import repository


@pytest.fixture(autouse=True)
def clear_repository() -> None:
    repository.datasets.clear()
    repository.evaluations.clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


@pytest.fixture
def fixture_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "fixtures"
