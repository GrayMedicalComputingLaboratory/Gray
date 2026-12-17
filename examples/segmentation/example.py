import torch

from grayai.inference import TTA

x = torch.arange(6.0).reshape(1, 1, 2, 3)
out = TTA(lambda t: t, x)
torch.testing.assert_close(x, out)

volume = torch.arange(24.0).reshape(1, 1, 3, 2, 4)
stack = volume[:, 0]
center = TTA(lambda t: t[:, 1:2], stack, mode="2.5d")
torch.testing.assert_close(center, volume[:, :, 1])

mask = TTA(torch.sigmoid, volume, mode="3d", space="probabilities")
torch.testing.assert_close(mask, volume.sigmoid())
