import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor, nn
from tinygrad.helpers import Context, GlobalCounters

def fill(t, vals):
  t.assign(Tensor(vals, dtype=t.dtype).reshape(t.shape)).realize()

XS = [
  [0.6, -0.2, 0.4],
  [0.1, 0.5, -0.3],
  [-0.4, 0.2, 0.7],
  [0.3, -0.6, 0.1],
]
YS = [1, 0, 1, 0]

def make():
  lin = nn.Linear(3, 2, bias=True)
  fill(lin.weight, [0.2, -0.1, 0.05, -0.2, 0.3, 0.1])
  fill(lin.bias, [0.02, -0.02])
  return lin

def fmt(t):
  return " ".join(f"{float(v):.6f}" for v in t.flatten().tolist())

def run(lr):
  GlobalCounters.reset()
  lin = make()
  opt = nn.optim.SGD([lin.weight, lin.bias], lr=lr, momentum=0.9)
  losses = []
  with Context(TRAINING=1):
    opt.zero_grad()
    for x, y in zip(XS, YS):
      loss = lin(Tensor([x])).sparse_categorical_crossentropy(Tensor([y]))
      losses.append(f"{loss.item():.6f}")
      loss.backward()
      opt.step()
      opt.zero_grad()
  tag = "A" if lr == 0.2 else "B"
  print(tag, "loss", " ".join(losses))
  print(tag, "w", fmt(lin.weight))
  print(tag, "bias", fmt(lin.bias))
  print(tag, "mom", fmt(opt.b[0]))
  print(tag, "mem", GlobalCounters.global_mem)
  print(tag, "rows", len(XS))

if __name__ == "__main__":
  run(0.2)
  run(0.05)
