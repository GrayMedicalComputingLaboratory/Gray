from __future__ import annotations

from pathlib import Path


def dicom_to_nifti(
    directory: str | Path, output: str | Path, *, series_uid: str | None = None
) -> Path:
    """Write a regularly spaced DICOM series to a new NIfTI file using GDCM ordering.

    Args:
        directory: Folder of conventional single-frame DICOM slices.
        output: New .nii or .nii.gz path. Its parent directory must exist.
        series_uid: SeriesInstanceUID to select when the directory contains multiple series.

    Returns:
        The written NIfTI path. Existing files are never replaced.
    """
    import SimpleITK as sitk

    path = Path(output)
    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("expected .nii or .nii.gz")
    if path.exists():
        raise FileExistsError(path)
    reader = sitk.ImageSeriesReader()
    folder = str(directory)
    ids = reader.GetGDCMSeriesIDs(folder) or ()
    if not ids or (series_uid is not None and series_uid not in ids):
        raise ValueError("no matching DICOM series")
    if series_uid is None and len(ids) != 1:
        raise ValueError("multiple series, specify series_uid")
    files = reader.GetGDCMSeriesFileNames(folder, series_uid or ids[0])
    reader.SetFileNames(files)
    reader.MetaDataDictionaryArrayUpdateOn()
    image = reader.Execute()
    if image.GetDimension() != 3 or image.GetSize()[2] != len(files):
        raise ValueError("expected a single-frame slice series")
    for i in range(len(files)):
        if reader.HasMetaDataKey(i, "0020|0032"):
            position = tuple(map(float, reader.GetMetaData(i, "0020|0032").split("\\")))
            expected = image.TransformIndexToPhysicalPoint((0, 0, i))
            if len(position) != 3 or any(
                abs(a - b) > 0.01 for a, b in zip(position, expected, strict=True)
            ):
                raise ValueError("inconsistent slice positions")
    sitk.WriteImage(image, str(path))
    return path
