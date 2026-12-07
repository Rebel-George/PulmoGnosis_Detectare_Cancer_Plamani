"""Where a notebook run reads shared data from and where it writes its own results.

On the faculty server one account can share its downloaded data read-only with the others (a symlink such as
~/pulmognosis_data that points at a folder of that account on /bigdata). A run then reads the shared raw DICOM from there
and writes everything it produces to its own folder. The shared copy is only ever read: nothing here writes into it,
re-links it or deletes from it.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def _has_files(folder: Path) -> bool:
    try:
        return folder.is_dir() and any(folder.iterdir())
    except OSError:  # not allowed to list it
        return False


def find_raw(own_root: str | Path, shared_root: str | Path | None, name: str) -> Path:
    """The raw-DICOM folder of dataset `name`: the account's own download if it has one, else the shared copy, else the
    (possibly not yet existing) own folder that a download would fill."""
    own = Path(own_root) / "raw" / name
    if _has_files(own):
        return own
    if shared_root is not None:
        shared = Path(shared_root) / "raw" / name
        if _has_files(shared):
            return shared
    return own


def is_read_only(folder: str | Path) -> bool:
    """True for an existing folder this account cannot write into (the shared copy): nothing may be downloaded into it."""
    folder = Path(folder)
    return folder.exists() and not os.access(folder, os.W_OK | os.X_OK)


def link_shared(link: str | Path, shared: str | Path) -> str:
    """Create `link` -> `shared` (for example ~/pulmognosis_data -> the other account's folder) unless `link` exists."""
    link, shared = Path(link).expanduser(), Path(shared).expanduser()
    if link.exists() or link.is_symlink():
        return f"{link} există deja, nu o modific"
    if not shared.is_dir():
        raise FileNotFoundError(f"{shared} nu există sau nu este un folder (sau nu aveți voie să-l vedeți)")
    link.symlink_to(shared, target_is_directory=True)
    return f"{link} -> {shared}"


def point_data_link(link: str | Path, target: str | Path) -> str:
    """Make the repository's `data` symlink point at `target`, the folder this account can write into.

    The scripts read and write `data/...` by default. A link that points elsewhere (for example at the read-only shared
    data, as in the team guide) is re-pointed; a real folder is left alone and reported.
    """
    link, target = Path(link), Path(target)
    if link.is_symlink():
        if link.resolve() == target.resolve():
            return f"{link} -> {target}"
        old = os.readlink(link)
        link.unlink()
        link.symlink_to(target, target_is_directory=True)
        return f"{link} arăta spre {old}; acum arată spre {target}"
    if link.exists():
        return f"ATENȚIE: {link} este un folder real, nu o legătură; scripturile îl folosesc ca atare, nu {target}"
    link.symlink_to(target, target_is_directory=True)
    return f"{link} -> {target}"


def copy_missing(source_dir: str | Path, target_dir: str | Path, names: list[str]) -> dict[str, str]:
    """Copy each file of `names` that `target_dir` lacks from `source_dir`. Returns name -> 'există' / 'copiat' / 'lipsește'."""
    source_dir, target_dir = Path(source_dir), Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    state = {}
    for name in names:
        if (target_dir / name).exists():
            state[name] = "există"
        elif (source_dir / name).is_file():
            shutil.copy2(source_dir / name, target_dir / name)
            state[name] = "copiat"
        else:
            state[name] = "lipsește"
    return state


def safe_to_delete(folder: str | Path, own_root: str | Path) -> bool:
    """True only for a real folder inside `own_root`: never a symlink and never anything that resolves outside it."""
    folder, own_root = Path(folder), Path(own_root).resolve()
    if folder.is_symlink():
        return False
    resolved = folder.resolve()
    return resolved != own_root and own_root in resolved.parents
