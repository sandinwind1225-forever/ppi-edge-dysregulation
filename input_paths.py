"""Resolve a versioned analysis input in the documented or original directory layout."""

from collections import defaultdict
from functools import lru_cache
import hashlib
import os
from pathlib import Path


@lru_cache(maxsize=None)
def index_files(root):
    files = defaultdict(list)
    for directory, _, filenames in os.walk(root):
        for name in filenames:
            files[name].append(Path(directory) / name)
    return files


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def resolve_input(root, relative, expected_sha256):
    root = Path(root).resolve()
    expected = root / relative
    if expected.is_file():
        if sha256(expected) != expected_sha256:
            raise ValueError(f"Input checksum mismatch: {expected}")
        return expected
    basename = Path(relative).name
    for path in index_files(root).get(basename, ()):
        if sha256(path) == expected_sha256:
            return path
    raise FileNotFoundError(f"No input with the expected SHA-256: {relative} under {root}")
