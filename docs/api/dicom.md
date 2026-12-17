# grayai.dicom

::: grayai.dicom.apply_window
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from grayai.dicom import apply_window

pixels = apply_window([-1000, 0, 40, 300], center=40, width=400)
print(pixels)
```

::: grayai.dicom.to_hu
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import numpy as np
from pydicom.dataset import Dataset
from grayai.dicom import to_hu

ds = Dataset()
ds.Modality = "CT"
ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
ds.set_pixel_data(np.array([[0, 1024]], dtype=np.uint16), "MONOCHROME2", 12)
assert to_hu(ds).tolist() == [[-1024, 0]]
```

::: grayai.dicom.resample
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import SimpleITK as sitk
from grayai.dicom import resample

image = sitk.Image([32, 32, 5], sitk.sitkInt16)
image.SetSpacing((1, 1, 3))
out = resample(image, (1, 1, 1))
assert out.GetSize() == (32, 32, 13)
```

::: grayai.dicom.dicom_to_nifti
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import SimpleITK as sitk
from grayai.dicom import dicom_to_nifti

with TemporaryDirectory() as folder:
    image = sitk.Image([16, 16], sitk.sitkInt16)
    sitk.WriteImage(image, str(Path(folder) / "slice.dcm"))
    path = dicom_to_nifti(folder, Path(folder) / "scan.nii.gz")
    assert path.is_file()
```

::: grayai.dicom.anonymize
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from pydicom.dataset import Dataset
from grayai.dicom import anonymize

ds = Dataset()
ds.PatientName = "Demo^Patient"
ds.StudyInstanceUID = "1.2.3.4"
mapping = {}
copy = anonymize(ds, uid_map=mapping)
assert "PatientName" not in copy and "PatientName" in ds
```

::: grayai.dicom.get_spacing
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from pydicom.dataset import Dataset
from grayai.dicom import get_spacing

ds = Dataset()
ds.PixelSpacing = [0.8, 0.5]
ds.SpacingBetweenSlices = 2
assert get_spacing(ds) == (0.5, 0.8, 2.0)
```

::: grayai.dicom.convert_monochrome
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import numpy as np
from grayai.dicom import convert_monochrome

pixels = np.array([0, 128, 255], dtype=np.uint8)
assert convert_monochrome(pixels, "MONOCHROME1").tolist() == [255, 127, 0]
```

::: grayai.dicom.extract_slices
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import numpy as np
from grayai.dicom import extract_slices

volume = np.zeros((8, 32, 48))
stack = extract_slices(volume, axis=1, indices=[2, 4])
assert stack.shape == (2, 8, 48)
```

::: grayai.dicom.normalize_intensity
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
import numpy as np
from grayai.dicom import normalize_intensity

image = np.arange(25).reshape(5, 5)
result = normalize_intensity(image, method="percentile", percentiles=(5, 95))
assert result.shape == image.shape
assert result.min() == 0 and result.max() == 1
```
