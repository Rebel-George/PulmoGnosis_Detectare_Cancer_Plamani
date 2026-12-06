"""Import a dataset archive (for example the zip on Google Drive) into the data folder, safely.

- `verify_zip`    reads every member and checks its CRC, so a truncated or corrupt download is caught before anything
                  is extracted; reports the first bad members.
- `safe_extract`  extracts member by member and refuses anything that would land outside the destination
                  (absolute paths, `..`, drive letters, symlinks: the "zip slip" attack), skips `__MACOSX` and
                  similar junk, checks free disk space first, and skips members already extracted
                  (so it can be run again after an interruption).
- `detect_layout` says what the extracted folder contains (DICOM files, classifier cubes, segmentation volumes,
                  NIfTI, images, tables) and which script comes next. It looks inside, never at folder names.
"""

from __future__ import annotations

import shutil
import stat
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

JUNK = ("__macosx", ".ds_store", "thumbs.db")


class UnsafeArchive(ValueError):
    """The archive contains a member that would be written outside the destination."""


@dataclass
class ZipCheck:
    members: int
    bad: list[str] = field(default_factory=list)  # members whose CRC does not match, or that cannot be read
    error: str = ""  # the archive itself could not be opened

    @property
    def ok(self) -> bool:
        return not self.bad and not self.error


def verify_zip(path: str | Path, max_report: int = 20) -> ZipCheck:
    """Decompress every member and compare its CRC. Slow for big archives (reads everything), but certain."""
    try:
        with zipfile.ZipFile(path) as zf:
            members = zf.infolist()
            bad = []
            for info in members:
                if info.is_dir():
                    continue
                try:
                    with zf.open(info) as f:
                        while f.read(1 << 22):
                            pass
                except (zipfile.BadZipFile, RuntimeError, OSError, EOFError) as exc:
                    bad.append(f"{info.filename}: {type(exc).__name__}: {exc}")
                    if len(bad) >= max_report:
                        break
            return ZipCheck(len(members), bad)
    except (zipfile.BadZipFile, OSError) as exc:
        return ZipCheck(0, [], f"{type(exc).__name__}: {exc}")


def _target(dest: Path, name: str) -> Path | None:
    """Where member `name` goes, or None for junk; raises UnsafeArchive for a path that escapes `dest`."""
    posix = PurePosixPath(name.replace("\\", "/"))
    if any(part.lower() in JUNK for part in posix.parts):
        return None
    if posix.is_absolute() or ".." in posix.parts or (posix.parts and ":" in posix.parts[0]):
        raise UnsafeArchive(f"member would be written outside the destination: {name!r}")
    target = (dest / Path(*posix.parts)).resolve()
    if dest.resolve() not in target.parents and target != dest.resolve():
        raise UnsafeArchive(f"member would be written outside the destination: {name!r}")
    return target


def safe_extract(zip_path: str | Path, dest: str | Path, reserve_gb: float = 5.0, log=print) -> dict:
    """Extract `zip_path` into `dest`; returns {'extracted', 'skipped_existing', 'junk', 'bytes'}.

    All member paths are checked BEFORE the first file is written, so a hostile archive writes nothing.
    """
    dest = Path(dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        plan = []
        for info in infos:
            if stat.S_ISLNK(info.external_attr >> 16):
                raise UnsafeArchive(f"symbolic link in archive: {info.filename!r}")
            target = _target(dest, info.filename)
            plan.append((info, target))
        need = sum(i.file_size for i, t in plan if t is not None and not i.is_dir() and not (t.exists() and t.stat().st_size == i.file_size))
        free = shutil.disk_usage(dest).free
        if need + reserve_gb * 1e9 > free:
            raise OSError(f"extraction needs {need / 1e9:.1f} GB (+{reserve_gb:.0f} GB reserve) but only {free / 1e9:.1f} GB is free in {dest}")

        counts = {"extracted": 0, "skipped_existing": 0, "junk": 0, "bytes": 0}
        for n, (info, target) in enumerate(plan, 1):
            if target is None:
                counts["junk"] += 1
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and target.stat().st_size == info.file_size:
                counts["skipped_existing"] += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")  # a half-written file is never mistaken for a finished one
            with zf.open(info) as src, open(partial, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 22)
            partial.replace(target)
            counts["extracted"] += 1
            counts["bytes"] += info.file_size
            if n % 2000 == 0:
                log(f"  {n}/{len(plan)} members, {counts['bytes'] / 1e9:.1f} GB")
    return counts


@dataclass
class Layout:
    counts: dict[str, int]
    cube_keys: list[str] = field(default_factory=list)
    examples: dict[str, str] = field(default_factory=dict)

    def advice(self) -> str:
        c = self.counts
        if c.get("dicom"):
            return ("DICOM files found: scripts/build_cubes.py --raw <folder> --dataset nsclc|lung_dx builds the cubes "
                    "(layout does not matter: patients are read from the headers).")
        if c.get("cubes"):
            return "Classifier cubes (.npz with a 'ct' array) found: pass this folder as --nsclc-cubes / --lung-dx-cubes."
        if c.get("volumes"):
            return "Segmentation volumes (.npz with 'ct' and 'mask') found: pass this folder to scripts/train_unet.py."
        if c.get("nifti"):
            return "NIfTI files found: this project reads DICOM or its own .npz; a converter would be needed."
        if c.get("images"):
            return "Only 2D images found: that is the Kaggle slice set of model B, not a 3D dataset."
        return "Nothing recognisable found; run notebooks/00_inspect_dataset_zip.ipynb on the zip to see its contents."


def detect_layout(folder: str | Path, sample: int = 5) -> Layout:
    """Count what is inside `folder` by looking at the files themselves."""
    folder = Path(folder).expanduser()
    counts = {"dicom": 0, "cubes": 0, "volumes": 0, "nifti": 0, "images": 0, "tables": 0, "other_npz": 0}
    examples: dict[str, str] = {}
    cube_keys: list[str] = []
    checked_npz = 0
    for path in folder.rglob("*"):
        if not path.is_file() or path.name.endswith(".part"):
            continue
        name = path.name.lower()
        kind = None
        if name.endswith(".dcm"):
            kind = "dicom"
        elif name.endswith((".nii", ".nii.gz")):
            kind = "nifti"
        elif name.endswith((".png", ".jpg", ".jpeg")):
            kind = "images"
        elif name.endswith((".csv", ".xlsx", ".tsv", ".json")):
            kind = "tables"
        elif name.endswith(".npz"):
            if checked_npz < 20 or not (counts["cubes"] or counts["volumes"]):  # peek at the first few files only
                checked_npz += 1
                try:
                    with np.load(path, allow_pickle=False) as z:  # never unpickle anything from an archive
                        keys = set(z.files)
                        if "ct" in keys and "mask" in keys:
                            kind = "volumes"
                        elif "ct" in keys:
                            kind = "cubes"
                        if kind and not cube_keys:
                            cube_keys = sorted(keys)
                except Exception:
                    kind = "other_npz"
            else:
                kind = "cubes" if counts["cubes"] else "volumes"  # same folder, same kind as the files already inspected
        if kind:
            counts[kind] += 1
            examples.setdefault(kind, str(path.relative_to(folder)))
    return Layout({k: v for k, v in counts.items() if v}, cube_keys, examples)
