from __future__ import annotations

import pytest

from arl.runtime.environment import VirtualFileNotFoundError, VirtualFilesystem


def test_initial_files_are_copied() -> None:
    seed = {"a.txt": "1"}
    fs = VirtualFilesystem(seed)
    fs.write("a.txt", "2")
    assert seed == {"a.txt": "1"}


def test_read_missing_file_raises() -> None:
    with pytest.raises(VirtualFileNotFoundError):
        VirtualFilesystem().read("nope.txt")
