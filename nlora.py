import torch
import torch.nn as nn

class ResidualMLP(nn.Module):
  def __init__(self, in_features, out_features, depth, hidden_width):
    super().__init__()
    self.linear_in = nn.Linear(in_features, hidden_width)
    self.linear_out = nn.Linear(hidden_width, out_features)
    self.hidden_layers = nn.ModuleList([
        nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_width,hidden_width)
        ) for _ in range(depth)
      ])
  def forward(self, x):
    x = self.linear_in(x)
    for i in range(len(self.hidden_layers)):
      x = x + self.hidden_layers[i](x)
    return self.linear_out(x)


class NLoRA(nn.Module):
  def __init__(self, original_module, dim_in, dim_out, l, r):
    super().__init__()
    self.original_module = original_module
    for p in self.original_module.parameters():
      p.requires_grad = False
    self.rmlp = ResidualMLP(dim_in, dim_out, l, r)

  def forward(self, x):
    return self.original_module(x) + self.rmlp(x)
