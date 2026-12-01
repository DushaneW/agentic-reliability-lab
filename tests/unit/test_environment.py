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


def test_append_creates_missing_file() -> None:
    fs = VirtualFilesystem()
    fs.append("log.txt", "a")
    fs.append("log.txt", "b")
    assert fs.read("log.txt") == "ab"


def test_delete_removes_file() -> None:
    fs = VirtualFilesystem({"a.txt": "x"})
    fs.delete("a.txt")
    assert not fs.exists("a.txt")


def test_delete_missing_file_raises() -> None:
    with pytest.raises(VirtualFileNotFoundError):
        VirtualFilesystem().delete("nope.txt")


def test_list_files_is_sorted() -> None:
    fs = VirtualFilesystem({"b": "", "a": "", "c": ""})
    assert fs.list_files() == ["a", "b", "c"]


def test_snapshot_is_detached_copy() -> None:
    fs = VirtualFilesystem({"a.txt": "1"})
    snap = fs.snapshot()
    fs.write("a.txt", "2")
    assert snap["a.txt"] == "1"
