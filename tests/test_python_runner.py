import pytest

from app.python_runner import PythonSafetyError, run_python_analysis, validate_python_code


def test_python_runner_allows_in_memory_sorting() -> None:
    rows = [
        {"category": "Accessories", "total_revenue": 5},
        {"category": "Jeans", "total_revenue": 50},
        {"category": "Sweaters", "total_revenue": 15},
    ]

    result = run_python_analysis(
        (
            'def analyze(rows):\n'
            '    return sorted(rows, key=lambda row: float(row["total_revenue"]), '
            'reverse=True)[:2]'
        ),
        rows,
        timeout_seconds=2,
    )

    assert [row["total_revenue"] for row in result] == [50, 15]


@pytest.mark.parametrize(
    "code",
    [
        "def analyze(rows):\n    return open('/tmp/x').read()",
        "import os\ndef analyze(rows):\n    return rows",
        "def analyze(rows):\n    return eval('1 + 1')",
        "def analyze(rows):\n    return rows.__class__",
        "import subprocess\ndef analyze(rows):\n    return rows",
    ],
)
def test_python_runner_blocks_unsafe_code(code: str) -> None:
    with pytest.raises(PythonSafetyError):
        validate_python_code(code)
