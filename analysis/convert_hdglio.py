"""Convert HD-GLIO outputs to the common BraTS label convention."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


def convert(source: Path, destination: Path) -> None:
    """Map HD-GLIO label 1 to whole tumour and label 2 to enhancing tumour."""
    image = nib.load(source)
    values = np.asanyarray(image.dataobj)
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"Non-integer HD-GLIO labels in {source}.")
    converted = np.zeros(values.shape, dtype=np.uint8)
    converted[values == 1] = 2
    converted[values == 2] = 4
    unexpected = set(np.unique(values).tolist()) - {0, 1, 2}
    if unexpected:
        raise ValueError(f"Unexpected HD-GLIO labels {sorted(unexpected)} in {source}.")
    output = nib.Nifti1Image(converted, image.affine)
    output.header.set_zooms(tuple(float(z) for z in image.header.get_zooms()[:3]))
    output.header.set_xyzt_units("mm")
    nib.save(output, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.source.glob("*.nii.gz")):
        if path.name.startswith("._"):
            continue
        convert(path, args.destination / path.name)


if __name__ == "__main__":
    main()
