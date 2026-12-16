import torch

from grayai.inference import ModelEnsemble

x = torch.tensor([[1.0, 2.0]])
predict = ModelEnsemble([lambda t: t, lambda t: 2 * t])
assert predict(x).argmax(1).item() == 1
print(predict(x).argmax(1).item())
