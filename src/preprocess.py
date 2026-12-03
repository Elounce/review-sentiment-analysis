from pathlib import Path
import sys

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.core.preprocess import clean, get_slang_dict, normalize_slang  # noqa: E402

__all__ = ["clean", "get_slang_dict", "normalize_slang"]
