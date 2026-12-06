"""LIDC-IDRI nodule masks from the DICOM SEG objects hosted in IDC.

IDC stores one SEG per reader annotation, named "Segmentation of Nodule <N> - Annotation <id>", where N numbers
the nodule across readers (verified on LIDC-IDRI-0957: nodules 1 and 2, three readers each). The consensus
mask of a nodule marks the voxels that at least `agreement` of its readers outlined (pylidc's default is 0.5);
the patient's mask is the union over its nodules.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from pulmognosis.data.seg import rasterise_seg

NODULE_NUMBER = re.compile(r"Nodule\s+(\d+)", re.IGNORECASE)


def nodule_groups(index: pd.DataFrame, patient_id: str) -> dict[int, list[Path]]:
    """SEG files of a patient grouped by nodule number (SEGs whose description has no number are ignored)."""
    segs = index[(index["patient_id"] == patient_id) & (index["modality"] == "SEG")]
    groups: dict[int, list[Path]] = defaultdict(list)
    for path, description in zip(segs["path"], segs["description"]):
        match = NODULE_NUMBER.search(description)
        if match:
            groups[int(match.group(1))].append(Path(path))
    return dict(groups)


def consensus_mask(groups: dict[int, list[Path]], ct_image, agreement: float = 0.5) -> tuple[np.ndarray, dict]:
    """Union over nodules of the voxels outlined by at least `agreement` of that nodule's readers.

    Returns the boolean (z, y, x) mask on the grid of `ct_image` and counts (nodules used, annotations skipped
    because they did not lie on this CT's grid).
    """
    mask = np.zeros(ct_image.GetSize()[::-1], dtype=bool)
    used, skipped = 0, 0
    for paths in groups.values():
        votes, readers = np.zeros(mask.shape, dtype=np.int16), 0
        for path in paths:
            try:
                votes += rasterise_seg(path, ct_image)
                readers += 1
            except ValueError:
                skipped += 1
        if readers:
            mask |= votes >= agreement * readers
            used += 1
    return mask, {"nodules": used, "annotations_skipped": skipped}
