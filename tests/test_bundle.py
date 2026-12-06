"""Importing a dataset archive: integrity check, safe extraction, layout detection."""

import pathlib
import zipfile

import numpy as np
import pytest

from pulmognosis.data.bundle import UnsafeArchive, detect_layout, safe_extract, verify_zip


def _zip(path, members: dict[str, bytes]):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


def test_a_good_archive_verifies_and_a_truncated_one_does_not(tmp_path):
    good = _zip(tmp_path / "good.zip", {"a/x.bin": np.random.default_rng(0).bytes(50_000), "a/y.txt": b"hello" * 1000})
    check = verify_zip(good)
    assert check.ok and check.members == 2

    data = good.read_bytes()
    cut = tmp_path / "cut.zip"
    cut.write_bytes(data[: len(data) // 2])  # a download that stopped half way: the index at the end is gone
    assert not verify_zip(cut).ok and verify_zip(cut).error

    broken = bytearray(data)
    broken[100] ^= 0xFF  # a flipped byte inside the first member's data: the index is fine, the content is not
    flipped = tmp_path / "flipped.zip"
    flipped.write_bytes(bytes(broken))
    result = verify_zip(flipped)
    assert not result.ok and result.bad and result.bad[0].startswith("a/x.bin")


def test_extraction_writes_the_files_skips_junk_and_resumes(tmp_path):
    archive = _zip(tmp_path / "d.zip", {"cubes/P1.npz": b"1", "cubes/P2.npz": b"22", "__MACOSX/cubes/._P1.npz": b"junk", ".DS_Store": b"x"})
    dest = tmp_path / "out"
    first = safe_extract(archive, dest, reserve_gb=0)
    assert first["extracted"] == 2 and first["junk"] == 2
    assert (dest / "cubes" / "P2.npz").read_bytes() == b"22" and not (dest / "__MACOSX").exists()
    second = safe_extract(archive, dest, reserve_gb=0)  # run again after an interruption: nothing is redone
    assert second["extracted"] == 0 and second["skipped_existing"] == 2


@pytest.mark.parametrize("name", ["../escape.txt", "a/../../escape.txt", "/abs/escape.txt", "C:/Windows/escape.txt", "..\\escape.txt"])
def test_members_that_escape_the_destination_are_refused_and_nothing_is_written(tmp_path, name):
    archive = _zip(tmp_path / "evil.zip", {"fine.txt": b"ok", name: b"bad"})
    dest = tmp_path / "out" / "inner"
    with pytest.raises(UnsafeArchive):
        safe_extract(archive, dest, reserve_gb=0)
    assert not (dest / "fine.txt").exists()  # the whole archive is checked before the first write
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "out" / "escape.txt").exists()


def test_symbolic_links_are_refused(tmp_path):
    path = tmp_path / "link.zip"
    with zipfile.ZipFile(path, "w") as z:
        info = zipfile.ZipInfo("link")
        info.external_attr = (0o120777 << 16)  # a symlink entry
        z.writestr(info, "/etc/passwd")
    with pytest.raises(UnsafeArchive, match="symbolic"):
        safe_extract(path, tmp_path / "out", reserve_gb=0)


def test_not_enough_disk_space_is_reported_before_extracting(tmp_path):
    archive = _zip(tmp_path / "a.zip", {"x": b"1" * 1000})
    with pytest.raises(OSError, match="needs"):
        safe_extract(archive, tmp_path / "out", reserve_gb=1e9)
    assert not (tmp_path / "out" / "x").exists()


def test_layout_detection_looks_inside_files_not_at_folder_names(tmp_path):
    cubes = tmp_path / "anything_at_all"
    cubes.mkdir()
    for i in range(3):
        np.savez(cubes / f"R01-00{i}.npz", ct=np.zeros((4, 4, 4), np.float16), pet=np.zeros((4, 4, 4)))
    layout = detect_layout(tmp_path)
    assert layout.counts == {"cubes": 3} and "ct" in layout.cube_keys and "build_cubes" not in layout.advice()
    assert "--nsclc-cubes" in layout.advice()

    seg = tmp_path / "seg"
    seg.mkdir()
    np.savez(seg / "v.npz", ct=np.zeros((4, 4, 4), np.int16), mask=np.zeros((4, 4, 4), bool), origin=np.zeros(3), spacing=1.5)
    assert detect_layout(seg).counts == {"volumes": 1} and "train_unet" in detect_layout(seg).advice()

    dicom = tmp_path / "dcm"
    dicom.mkdir()
    (dicom / "1.dcm").write_bytes(b"x")
    assert detect_layout(dicom).counts == {"dicom": 1} and "build_cubes" in detect_layout(dicom).advice()
    assert detect_layout(tmp_path / "dcm" / "nothing_here").counts == {} and "inspect_dataset_zip" in detect_layout(tmp_path / "nope").advice()


class _Payload:
    """Unpickling this writes a marker file: it stands for code hidden in a hostile .npz."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (pathlib.Path.write_text, (self.marker, "executed"))


def test_pickled_arrays_inside_an_archive_are_never_executed(tmp_path):
    folder, marker = tmp_path / "x", tmp_path / "marker.txt"
    folder.mkdir()
    np.savez(folder / "evil.npz", ct=np.array([_Payload(marker)], dtype=object))
    detect_layout(folder)
    assert not marker.exists()  # reading the layout never unpickles anything
    with pytest.raises(ValueError):  # and the project's own loader refuses such files too
        with np.load(folder / "evil.npz", allow_pickle=False) as z:
            z["ct"]
    assert not marker.exists()
