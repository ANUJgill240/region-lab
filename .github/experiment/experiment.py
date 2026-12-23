from pathlib import Path
import numpy as np

report = []
def result(label, number):
    assert np.isfinite(number)
    report.append(f"| {label} | {number:.4f} |")


from io import BytesIO
from urllib.request import urlopen
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

torch.manual_seed(42)
torch.set_num_threads(2)
source = "https://raw.githubusercontent.com/zhixuhao/unet/7d08c6cf3293e0e772433c251aa3a70eb43166ce/data/membrane/train/"
def load(i):
    def channel(folder, mode):
        with urlopen(f"{source}{folder}/{i}.png",timeout=60) as r:
            im = Image.open(BytesIO(r.read())).convert("L").resize((128,128), mode)
        return torch.tensor(np.array(im),dtype=torch.float32)/255
    return channel("image",Image.Resampling.BILINEAR), channel("label",Image.Resampling.NEAREST)
with ThreadPoolExecutor(4) as pool:
    images, labels = zip(*pool.map(load,range(30)))
x = torch.stack(images)[:,None]
y = (torch.stack(labels)[:,None] < .5).float()
assert 0 < y.mean() < 1

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1), nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1), nn.ReLU())

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.a, self.b, self.center = block(1,8), block(8,16), block(16,32)
        self.up_b = nn.ConvTranspose2d(32,16,2,stride=2)
        self.up_a = nn.ConvTranspose2d(16,8,2,stride=2)
        self.c, self.d = block(32,16), block(16,8)
        self.out = nn.Conv2d(8,1,1)

    def forward(self,x):
        a = self.a(x)
        b = self.b(self.pool(a))
        c = self.c(torch.cat([b,self.up_b(self.center(self.pool(b)))],1))
        return self.out(self.d(torch.cat([a,self.up_a(c)],1)))

model = UNet()
optimizer = torch.optim.Adam(model.parameters(), lr=.003)
weight = (1-y[:22].mean())/y[:22].mean()
for epoch in range(35):
    for idx in torch.randperm(22).split(4):
        logits = model(x[idx])
        loss = binary_cross_entropy_with_logits(logits,y[idx],pos_weight=weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
with torch.no_grad():
    pred = model.eval()(x[24:]) > 0
target = y[24:].bool()
assert pred.shape == target.shape
for label, mask in [("All foreground",torch.ones_like(pred)),("U-Net",pred)]:
    hits = (mask & target).sum().item()
    result(label+" IoU",hits/(mask | target).sum().item())
    result(label+" Dice",2*hits/(mask.sum()+target.sum()).item())
description = "A two-level U-Net segments dark mask pixels in [ISBI EM membrane slices](https://github.com/zhixuhao/unet/tree/7d08c6cf3293e0e772433c251aa3a70eb43166ce/data/membrane/train). Slices 0–21 train the network. Slices 22–23 form a gap before six held-out slices. Scores pool pixels at 128 × 128 resolution."
limits = "All slices come from one stack. Adjacent tissue is correlated. This small experiment cannot establish performance on another specimen. The original color clustering demo has a different objective."

assert len(report) >= 2
Path("EXPERIMENT.md").write_text(
    "# U-Net on labeled microscopy slices\n\n" + description + "\n\n| Measure | Value |\n|---|---:|\n" +
    "\n".join(report) + "\n\n" + limits +
    "\n\nReproduce from the repository root with Python 3.12. Install requirements.txt and experiment-requirements.txt, then run `python experiment.py` in a clean checkout. The original API remains available.\n", encoding="utf8")
