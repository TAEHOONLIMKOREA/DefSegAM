"""1036² · 배치 4 에서 손실 한 번 (값 + 역전파) 의 시간 — 가중 CE / + Lovász / OHEM."""
import time, torch
from DefSeg_AM.experiments.segmentation.sj_V2_imbalance.models.losses import make_criterion
dev = "cuda"; torch.manual_seed(0)
w = torch.tensor([0.47, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], device=dev)
lab = torch.randint(0, 10, (4, 1036, 1036), device=dev); lab[torch.rand(4, 1036, 1036, device=dev) < 0.8] = 0; lab[:, :20] = -1
for name in ("ce", "ce+lovasz", "ohem", "ohem+lovasz"):
    crit = make_criterion(name, w)
    ts = []
    for i in range(6):
        z = torch.randn(4, 10, 1036, 1036, device=dev, requires_grad=True)
        torch.cuda.synchronize(); t = time.time()
        loss = crit(z, lab); loss.backward()
        torch.cuda.synchronize(); ts.append(time.time() - t)
    print(f"{name:12s} {1000 * sum(ts[2:]) / len(ts[2:]):7.1f} ms/step  loss {loss.item():.4f}  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
