"""MangaZero wrapper for :mod:`Data.chapter_context`."""

from __future__ import annotations

import sys

try:
    from Data.chapter_context import main
except ModuleNotFoundError:  # direct execution with only Data/ on sys.path
    from chapter_context import main


if __name__ == "__main__":
    sys.argv[1:1] = ["--dataset", "mangazero"]
    main()
