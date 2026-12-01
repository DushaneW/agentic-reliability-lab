from __future__ import annotations

from arl.runtime.environment import VirtualFilesystem


def test_initial_files_are_copied() -> None:
    seed = {"a.txt": "1"}
    fs = VirtualFilesystem(seed)
    fs.write("a.txt", "2")
    assert seed == {"a.txt": "1"}
