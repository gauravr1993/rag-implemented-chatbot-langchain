"""Compatibility entry point for the combined golden retrieval evaluation."""
from pathlib import Path
import sys

import pytest

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    raise SystemExit(pytest.main([str(root / "evals/test_retrieval.py"), "-v", "-s"]))
