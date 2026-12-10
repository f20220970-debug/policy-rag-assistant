import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from corpus.build_corpus import main as build  # noqa: E402
from rag.chunking import load_corpus  # noqa: E402


@pytest.fixture(scope="session")
def chunks(tmp_path_factory):
    folder = tmp_path_factory.mktemp("corpus")
    build(str(folder))
    return load_corpus(folder)
