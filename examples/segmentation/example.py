import torch

from grayai.inference import spatial_tta
from grayai.losses import DiceLoss

x = torch.arange(6.0).reshape(1, 1, 2, 3)
out = spatial_tta(lambda t: t, x)
torch.testing.assert_close(x, out)
print(float(DiceLoss()(out, torch.ones_like(out))))

volume = torch.arange(24.0).reshape(1, 1, 3, 2, 4)
stack = volume[:, 0]
center = spatial_tta(lambda t: t[:, 1:2], stack, mode="2.5d")
torch.testing.assert_close(center, volume[:, :, 1])

mask = spatial_tta(torch.sigmoid, volume, mode="3d", space="probabilities")
torch.testing.assert_close(mask, volume.sigmoid())
