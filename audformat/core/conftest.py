import contextlib
from doctest import ELLIPSIS
from doctest import NORMALIZE_WHITESPACE
import tempfile

import numpy as np
import pandas as pd
import pytest
import sybil
from sybil.parsers.rest import DocTestParser
from sybil.parsers.rest import SkipParser

import audeer
import audiofile


@pytest.fixture(scope="module", autouse=True)
def pandas_display():
    r"""Show dataframes independent of the terminal.

    By default,
    pandas adjusts the number of displayed columns
    to the width of the terminal.
    Instead, show a fixed number of columns
    and never wrap them.

    """
    with pd.option_context("display.max_columns", 5, "display.width", 1000):
        yield


@pytest.fixture(scope="package", autouse=True)
def prepare_docstring_tests(doctest_namespace):
    # Prepare files and tmp folder needed in doctests
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        doctest_namespace["tmp"] = tmp

        # audformat.utils.to_filewise_index()
        audiofile.write("f.wav", np.ones((1, 8000)), 8000)

        yield


# Doctests show dataframes as displayed by ``pandas>=3.1``,
# which uses the same number of decimal places
# for all timedelta values of an index level or column.
# Older versions of pandas drop trailing zeros,
# and would fail the doctests
DOCTESTS_SUPPORTED = audeer.LooseVersion(pd.__version__) >= audeer.LooseVersion("3.1")


parsers = [
    DocTestParser(optionflags=ELLIPSIS + NORMALIZE_WHITESPACE),
    SkipParser(),
]
if DOCTESTS_SUPPORTED:
    pytest_collect_file = sybil.Sybil(
        parsers=parsers,
        pattern="*.py",
        fixtures=["pandas_display", "prepare_docstring_tests"],
    ).pytest()
