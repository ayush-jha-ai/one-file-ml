"""Make `from model import ...` resolve to the model.py next to each test file.

Every concept folder has a file called model.py. Before pytest imports a test module
we put that module's folder first on sys.path and forget any previously imported
`model`, so each test file sees its own implementation.
"""

import os
import re
import sys
from pathlib import Path

# The matrices here are tiny, so multi-threaded BLAS (alongside PyTorch's own thread pool)
# spends more time coordinating threads than computing. Set before NumPy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pytest  # noqa: E402


def _use_folder(folder: Path) -> None:
    sys.modules.pop("model", None)
    sys.path.insert(0, str(folder))


def pytest_pycollect_makemodule(module_path, parent):
    _use_folder(Path(module_path).parent)


def _run_readme_snippets(test_file: str) -> int:
    """Execute every ```python block in the README beside `test_file`.

    The "Where it breaks" examples contain asserts, so this test fails if a claim
    in a README stops being true. Returns the number of blocks run.
    """
    folder = Path(test_file).parent
    text = (folder / "README.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    for block in blocks:
        _use_folder(folder)
        exec(compile(block, str(folder / "README.md"), "exec"), {"__name__": "__readme__"})
    return len(blocks)


@pytest.fixture
def run_readme():
    """Fixture form of _run_readme_snippets, so test files need no extra imports."""
    return _run_readme_snippets


def _check_lesson_readme(test_file: str, code_name: str) -> int:
    """For a beginner lesson: every "[line N](code.py#LN)" link must sit in a line of the
    README that quotes, in backticks, code really found on line N. Also checks the
    writing rules. Returns the number of links checked."""
    folder = Path(test_file).parent
    lines = (folder / code_name).read_text().splitlines()
    readme = (folder / "README.md").read_text()
    pattern = re.escape(code_name) + r"#L(\d+)(?:-L(\d+))?"
    checked = 0
    for paragraph in readme.split("\n"):
        for start, end in re.findall(pattern, paragraph):
            linked = " ".join(lines[int(start) - 1: int(end or start)])
            quoted = re.findall(r"`([^`]+)`", paragraph)
            assert any(q in linked for q in quoted), paragraph
            checked += 1
    assert "—" not in readme, "no em dashes"
    for word in ("simply", "obviously", "trivially"):
        assert word not in readme.lower(), word
    return checked


@pytest.fixture
def check_lesson_readme():
    return _check_lesson_readme
