import numpy as np
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from grayai.dicom import (
    anonymize,
    apply_window,
    convert_monochrome,
    dicom_to_nifti,
    extract_slices,
    get_spacing,
    resample,
    to_hu,
)


def ct(z=0):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Modality = "CT"
    ds.RescaleIntercept = -1024
    ds.RescaleSlope = 2
    ds.RescaleType = "HU"
    ds.PixelSpacing = [0.8, 0.5]
    ds.ImagePositionPatient = [5, 10, 20 + z * 2]
    ds.ImageOrientationPatient = [0, 1, 0, -1, 0, 0]
    ds.set_pixel_data(np.arange(12, dtype=np.int16).reshape(3, 4) + z, "MONOCHROME2", 16)
    return ds


def test_window_and_inversion():
    image = apply_window([-2, -1, 0, 1, 2], 0, 4)
    assert image.tolist() == [0, 85, 170, 255, 255]
    assert apply_window([-1, 0], 0, 1).tolist() == [0, 255]
    assert convert_monochrome(image, "MONOCHROME1").tolist() == [255, 170, 85, 0, 0]
    np.testing.assert_array_equal(convert_monochrome(image, "MONOCHROME2"), image)
    with pytest.raises(TypeError):
        convert_monochrome(image.astype(float), "MONOCHROME1")
    with pytest.raises(ValueError):
        convert_monochrome(image, "RGB")
    with pytest.raises(ValueError):
        apply_window(image, 0, 0)
    with pytest.raises(ValueError):
        apply_window([np.nan], 0, 1)


def test_hu():
    ds = ct()
    assert to_hu(ds).dtype == np.float32
    np.testing.assert_array_equal(to_hu(ds), ds.pixel_array * 2 - 1024)
    for key, value in [
        ("Modality", "MR"),
        ("RescaleType", "OD"),
        ("RescaleSlope", 0),
        ("PerFrameFunctionalGroupsSequence", []),
    ]:
        ds = ct()
        setattr(ds, key, value)
        with pytest.raises(ValueError):
            to_hu(ds)
    ds = ct()
    del ds.RescaleSlope
    with pytest.raises(ValueError):
        to_hu(ds)


def test_spacing_and_slices():
    ds = ct()
    ds.SliceThickness = 9
    assert get_spacing(ds) == (0.5, 0.8)
    ds.SpacingBetweenSlices = 2
    assert get_spacing(ds) == (0.5, 0.8, 2)
    with pytest.raises(ValueError):
        get_spacing(Dataset())
    a = np.arange(24).reshape(2, 3, 4)
    assert np.shares_memory(a, extract_slices(a))
    np.testing.assert_array_equal(extract_slices(a, 1, [2, 0]), np.stack([a[:, 2], a[:, 0]]))
    assert extract_slices(a, 2).shape == (4, 2, 3)
    with pytest.raises(ValueError):
        extract_slices(a, 0, [-1])
    with pytest.raises(ValueError):
        extract_slices(a[0])


def test_resample():
    image = sitk.GetImageFromArray(np.array([[0, 3], [0, 3]], dtype=np.uint8))
    image.SetSpacing((2, 1))
    image.SetDirection((0, 1, -1, 0))
    image.SetOrigin((5, 8))
    out = resample(image, (1, 1))
    assert out.GetOrigin() == image.GetOrigin() and out.GetDirection() == image.GetDirection()
    assert out.GetSize() == (3, 2) and out[1, 0] == 1.5
    mask = resample(image, (1, 1), is_mask=True)
    assert mask.GetPixelID() == image.GetPixelID()
    assert set(sitk.GetArrayFromImage(mask).flat) == {0, 3}
    for invalid in [(0, 1), (1, 1, 1)]:
        with pytest.raises(ValueError):
            resample(image, invalid)


def test_series(tmp_path):
    uid, study = generate_uid(), generate_uid()
    path = tmp_path / "vol.nii.gz"
    with pytest.raises(ValueError, match="no matching"):
        dicom_to_nifti(tmp_path, path)
    for z in range(3):
        ds = ct(z)
        ds.SeriesInstanceUID = uid
        ds.StudyInstanceUID = study
        ds.save_as(tmp_path / f"{3 - z}.dcm", enforce_file_format=True)
    ct().save_as(tmp_path / "extra.dcm", enforce_file_format=True)
    with pytest.raises(ValueError, match="multiple"):
        dicom_to_nifti(tmp_path, path)
    with pytest.raises(ValueError, match="nii"):
        dicom_to_nifti(tmp_path, tmp_path / "bad.dcm")
    assert dicom_to_nifti(tmp_path, path, series_uid=uid) == path
    image = sitk.ReadImage(str(path))
    assert get_spacing(image) == pytest.approx((0.5, 0.8, 2))
    assert image.GetOrigin() == pytest.approx((5, 10, 20))
    assert image.GetDirection() == pytest.approx((0, -1, 0, 1, 0, 0, 0, 0, 1))
    assert resample(image, (0.5, 0.8, 1)).GetSize() == (4, 3, 5)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(image), np.stack([to_hu(ct(z)) for z in range(3)])
    )
    with pytest.raises(FileExistsError):
        dicom_to_nifti(tmp_path, path, series_uid=uid)
    ds = ct(5)
    ds.SeriesInstanceUID = uid
    ds.StudyInstanceUID = study
    ds.save_as(tmp_path / "gap.dcm", enforce_file_format=True)
    with pytest.raises(ValueError, match="positions"):
        dicom_to_nifti(tmp_path, tmp_path / "gap.nii", series_uid=uid)


def test_metadata_redaction():
    source = ct()
    source.PatientName = "Test^Person"
    source.PatientID = "123"
    source.StudyDate = "20000201"
    source.preamble = b"x" * 128
    source.file_meta.SourceApplicationEntityTitle = "TEST"
    ref = Dataset()
    ref.ReferencedSOPInstanceUID = source.SOPInstanceUID
    ref.ReferencedSOPClassUID = source.SOPClassUID
    ref.add_new((0x0011, 0x1001), "LO", "private")
    ref.PatientID = "123"
    source.ReferencedImageSequence = [ref]
    mapping = {}
    result = anonymize(source, uid_map=mapping)
    child = result.ReferencedImageSequence[0]
    assert "PatientID" not in child and (0x0011, 0x1001) not in child
    assert "PatientName" not in result and "StudyDate" not in result
    assert result.preamble == bytes(128)
    assert source.PatientID == "123" and ref.PatientID == "123"
    assert result.SOPInstanceUID != source.SOPInstanceUID
    assert (
        child.ReferencedSOPInstanceUID
        == result.file_meta.MediaStorageSOPInstanceUID
        == result.SOPInstanceUID
    )
    assert child.ReferencedSOPClassUID == source.SOPClassUID
    assert "SourceApplicationEntityTitle" not in result.file_meta
    assert result.PixelData == source.PixelData
    assert anonymize(source, uid_map=mapping).StudyInstanceUID == result.StudyInstanceUID
    assert anonymize(Dataset()) == Dataset()
