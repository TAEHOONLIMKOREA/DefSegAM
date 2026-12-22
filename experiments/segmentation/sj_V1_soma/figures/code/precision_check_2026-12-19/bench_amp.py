"""백본만 반정밀도 (autocast) 로 돌릴 때의 메모리 · 속도 — 선택지로 보여 주려는 측정."""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import torch, torch.nn.functional as F
from DefSeg_AM.experiments.segmentation.sj_V1_soma.models.model_soma import SomaDefSegModel

dev = torch.device("cuda"); S = 1036

class AmpSoma(SomaDefSegModel):
    amp_dtype = torch.bfloat16
    def _multi_scale_features(self, img):
        with torch.autocast("cuda", dtype=self.amp_dtype):
            feats = super()._multi_scale_features(img)
        return [f.float() for f in feats]

def bench(tag, bs, dtype, steps=6, **kw):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0); AmpSoma.amp_dtype = dtype
    m = AmpSoma(backbone_name="dinov2_vitb14_reg", n_classes=10, **kw).to(dev); m.train(); m.backbone.eval()
    opt = torch.optim.AdamW(m.trainable_parameters(), lr=1e-4)
    x0 = torch.rand(bs, 3, S, S, device=dev); x1 = torch.rand(bs, 3, S, S, device=dev); y = torch.randint(0, 10, (bs, S, S), device=dev)
    ts = []
    try:
        for i in range(steps):
            torch.cuda.synchronize(); t = time.time()
            loss = F.cross_entropy(m(x0, x1), y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            torch.cuda.synchronize(); ts.append(time.time() - t)
        r = {"tag": tag, "bs": bs, "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2),
             "s_per_step": round(sum(ts[2:]) / len(ts[2:]), 3), "loss": round(float(loss), 4)}
    except torch.OutOfMemoryError:
        r = {"tag": tag, "bs": bs, "oom": True}
    del m, opt; print(json.dumps(r), flush=True)

bench("soma bf16 backbone", 4, torch.bfloat16)
bench("soma bf16 backbone + grad ckpt", 4, torch.bfloat16, grad_checkpoint=True)
bench("soma fp16 backbone", 4, torch.float16)
