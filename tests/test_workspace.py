"""The shared read-only data folder and the account's own writable one."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

from pulmognosis import workspace


def _can_symlink() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            (Path(tmp) / "link").symlink_to(Path(tmp), target_is_directory=True)
        except (OSError, NotImplementedError):
            return False
    return True


needs_symlinks = pytest.mark.skipif(not _can_symlink(), reason="this account cannot create symlinks (Windows needs developer mode)")


def _dicom_dir(root, name, patients=2):
    folder = root / "raw" / name
    for i in range(patients):
        (folder / f"P{i}").mkdir(parents=True)
        (folder / f"P{i}" / "a.dcm").write_bytes(b"x")
    return folder


def test_own_download_wins_then_the_shared_copy_then_the_own_empty_folder(tmp_path):
    own, shared = tmp_path / "own", tmp_path / "shared"
    shared_nsclc = _dicom_dir(shared, "nsclc")
    assert workspace.find_raw(own, shared, "nsclc") == shared_nsclc  # nothing of one's own: use the shared copy
    own_nsclc = _dicom_dir(own, "nsclc")
    assert workspace.find_raw(own, shared, "nsclc") == own_nsclc  # an own download is preferred
    assert workspace.find_raw(own, shared, "lidc") == own / "raw" / "lidc"  # nowhere: where a download would go
    assert workspace.find_raw(own, None, "lidc") == own / "raw" / "lidc"


def test_an_empty_folder_does_not_count_as_data(tmp_path):
    own, shared = tmp_path / "own", tmp_path / "shared"
    (shared / "raw" / "nsclc").mkdir(parents=True)  # exists but empty: a failed or interrupted copy
    assert workspace.find_raw(own, shared, "nsclc") == own / "raw" / "nsclc"


def test_read_only_detection_follows_the_permissions_reported_by_the_system(tmp_path, monkeypatch):
    folder = tmp_path / "shared"
    folder.mkdir()
    assert not workspace.is_read_only(folder)
    assert not workspace.is_read_only(tmp_path / "does_not_exist")  # nothing there: a download may create it
    monkeypatch.setattr(workspace.os, "access", lambda path, mode: False)
    assert workspace.is_read_only(folder)


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs real permissions and a non-root user")
def test_a_folder_without_write_permission_is_read_only_for_real(tmp_path):
    folder = tmp_path / "shared"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        assert workspace.is_read_only(folder)
    finally:
        folder.chmod(0o755)


@needs_symlinks
def test_the_shared_link_is_created_once_and_never_replaced(tmp_path):
    shared = tmp_path / "other_account" / "pulmognosis_data"
    shared.mkdir(parents=True)
    link = tmp_path / "home" / "pulmognosis_data"
    link.parent.mkdir()
    assert "->" in workspace.link_shared(link, shared) and link.resolve() == shared.resolve()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert "există deja" in workspace.link_shared(link, elsewhere)
    assert link.resolve() == shared.resolve()  # the existing link is left as it was
    with pytest.raises(FileNotFoundError):
        workspace.link_shared(tmp_path / "home" / "other", tmp_path / "no_such_folder")


@needs_symlinks
def test_the_repository_data_link_is_pointed_at_the_writable_folder_and_a_real_folder_is_left_alone(tmp_path):
    shared, own = tmp_path / "shared", tmp_path / "own"
    shared.mkdir()
    own.mkdir()
    link = tmp_path / "repo" / "data"
    link.parent.mkdir()
    link.symlink_to(shared, target_is_directory=True)  # as in the team guide: data -> the shared folder
    message = workspace.point_data_link(link, own)
    assert link.resolve() == own.resolve() and "acum arată spre" in message
    assert workspace.point_data_link(link, own).endswith(str(own)) and link.resolve() == own.resolve()  # already right: unchanged
    assert shared.exists() and not any(shared.iterdir())  # the shared folder itself was not touched

    real = tmp_path / "repo2" / "data"
    real.mkdir(parents=True)
    (real / "samples").mkdir()
    assert "ATENȚIE" in workspace.point_data_link(real, own)
    assert real.is_dir() and not real.is_symlink() and (real / "samples").exists()  # nothing replaced or deleted

    fresh = tmp_path / "repo3" / "data"
    fresh.parent.mkdir()
    workspace.point_data_link(fresh, own)
    assert fresh.resolve() == own.resolve()


def test_metadata_is_copied_from_the_shared_folder_only_when_missing(tmp_path):
    shared, own = tmp_path / "shared", tmp_path / "own"
    shared.mkdir()
    (shared / "a.csv").write_text("shared a")
    (shared / "b.csv").write_text("shared b")
    own.mkdir()
    (own / "b.csv").write_text("own b")
    state = workspace.copy_missing(shared, own, ["a.csv", "b.csv", "c.csv"])
    assert state == {"a.csv": "copiat", "b.csv": "există", "c.csv": "lipsește"}
    assert (own / "a.csv").read_text() == "shared a" and (own / "b.csv").read_text() == "own b"  # an own file is never overwritten
    assert sorted(p.name for p in shared.iterdir()) == ["a.csv", "b.csv"]  # the shared folder is unchanged
    assert workspace.copy_missing(tmp_path / "no_shared", tmp_path / "new_own", ["a.csv"]) == {"a.csv": "lipsește"}


@needs_symlinks
def test_only_real_folders_inside_the_own_root_may_be_deleted(tmp_path):
    own, shared = tmp_path / "own", tmp_path / "shared"
    mine = _dicom_dir(own, "lidc")
    theirs = _dicom_dir(shared, "nsclc")
    assert workspace.safe_to_delete(mine, own)
    assert not workspace.safe_to_delete(theirs, own)  # somebody else's data
    linked = own / "raw" / "nsclc"
    linked.symlink_to(theirs, target_is_directory=True)
    assert not workspace.safe_to_delete(linked, own)  # a link into the shared folder inside the own one
    assert not workspace.safe_to_delete(own, own)  # never the root itself
    assert not workspace.safe_to_delete(tmp_path, own)  # nor anything above it


def test_deletion_guard_without_symlinks(tmp_path):
    own, shared = tmp_path / "own", tmp_path / "shared"
    mine, theirs = _dicom_dir(own, "lidc"), _dicom_dir(shared, "nsclc")
    assert workspace.safe_to_delete(mine, own) and not workspace.safe_to_delete(theirs, own)
    assert not workspace.safe_to_delete(own, own) and not workspace.safe_to_delete(tmp_path, own)
