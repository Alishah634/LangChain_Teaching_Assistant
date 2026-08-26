from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def book_pdf() -> Path:
    return FIXTURES / "sample_book.pdf"


@pytest.fixture
def paper_pdf() -> Path:
    return FIXTURES / "sample_paper.pdf"


@pytest.fixture
def book_txt() -> Path:
    return FIXTURES / "sample_book.txt"


@pytest.fixture
def parts_book_pdf() -> Path:
    """A book whose outline level 1 is Parts, with chapters one level down,
    plus the usual front and back matter. Mirrors a real textbook."""
    return FIXTURES / "parts_book.pdf"
