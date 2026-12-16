import torch

from grayai.inference import blend

# Both predictions refer to the same box in the same pixel coordinates.
boxes = [torch.tensor([[1.0, 2.0, 3.0, 5.0]]), torch.tensor([[3.0, 2.0, 5.0, 5.0]])]
result = blend(boxes, space="values")
torch.testing.assert_close(result, torch.tensor([[2.0, 2.0, 4.0, 5.0]]))
print(result)
