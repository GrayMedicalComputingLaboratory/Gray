import torch

from grayai.inference import spatial_tta
from grayai.losses import DiceLoss

x = torch.arange(6.0).reshape(1, 1, 2, 3)
out = spatial_tta(lambda t: t, x)
torch.testing.assert_close(x, out)
print(float(DiceLoss()(out, torch.ones_like(out))))
