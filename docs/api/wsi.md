# grayai.wsi

::: grayai.wsi.get_thumbnail
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from openslide import ImageSlide
from PIL import Image
from grayai.wsi import get_thumbnail

with ImageSlide(Image.new("RGB", (800, 400))) as slide:
    thumb = get_thumbnail(slide, size=256)
    assert thumb.size == (256, 128)
```

::: grayai.wsi.get_mpp
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from types import SimpleNamespace
from grayai.wsi import get_mpp

slide = SimpleNamespace(properties={"openslide.mpp-x": "0.25", "openslide.mpp-y": "0.25"})
assert get_mpp(slide) == (0.25, 0.25)
```

::: grayai.wsi.extract_patches
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from openslide import ImageSlide
from PIL import Image
from grayai.wsi import extract_patches

with ImageSlide(Image.new("RGB", (512, 512))) as slide:
    for (x, y), patch in extract_patches(slide, patch_size=256, overlap=0.5):
        print(x, y, patch.size)
```

::: grayai.wsi.patch_coordinates
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from openslide import ImageSlide
from PIL import Image
from grayai.wsi import patch_coordinates

with ImageSlide(Image.new("RGB", (512, 256))) as slide:
    coords = list(patch_coordinates(slide, patch_size=256, stride=128))
    assert coords == [(0, 0), (128, 0), (256, 0)]
```

::: grayai.wsi.generate_heatmap
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
from openslide import ImageSlide
from PIL import Image
from grayai.wsi import generate_heatmap, patch_coordinates

with ImageSlide(Image.new("RGB", (512, 512), "white")) as slide:
    coords = list(patch_coordinates(slide, patch_size=256, overlap=0.5))
    scores = [0.1, 0.2, 0.3, 0.2, 1.0, 0.7, 0.1, 0.4, 0.6]
    heatmap = generate_heatmap(
        slide, coords, scores, patch_size=256, overlap=0.5,
        blur=True, cmap="coolwarm", alpha=0.5,
    )
    assert heatmap.size == (512, 512)
```
