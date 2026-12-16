import torch

from grayai.losses import giou_loss

boxes = torch.tensor([[1.0, 2.0, 3.0, 5.0]])
assert giou_loss(boxes, boxes).item() == 0
print(float(giou_loss(boxes, boxes + 1)))
