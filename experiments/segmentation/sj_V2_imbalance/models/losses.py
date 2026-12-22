"""sj_V2 의 손실 — 클래스 불균형 쪽 후보 (README.md).

- `lovasz_softmax` : Lovász-Softmax (Berman, Rannen Triki, Blaschko, CVPR 2018) — 클래스별 IoU (Jaccard) 의 볼록 확장을 직접 줄인다.
  배치의 유효 화소를 한데 모아 (배치 단위) 클래스마다 구하고, **그 배치에 정답 화소가 있는 클래스만** 평균한다 (논문 · mmseg 의 기본 `classes='present'`).
  확률이 0 / 1 인 (단단한) 예측에서는 값이 정확히 `1 − IoU_c` 의 평균이다 — `selftest()` 가 확인한다.
- `ohem_cross_entropy` : 어려운 화소만 학습하는 CE (OHEM — mmseg 의 `OHEMPixelSampler` 와 같은 규칙).
  정답 클래스의 확률이 `thresh` 보다 낮은 화소를 남기되, 장당 `min_kept` 개는 꼭 남긴다 (확률이 낮은 순서로).
- `tversky_loss` : 다중 클래스 Tversky 손실 (Salehi, Erdogmus, Gholipour 2017) — 놓친 화소 (FN) 와 잘못 칠한 화소 (FP) 에 **다른 무게** 를 주는 겹침 손실.
  `fn_weight > fp_weight` 면 재현율 쪽 (넉넉히 칠한다), 반대면 정밀도 쪽, 둘 다 0.5 면 Dice 손실이다. `gamma < 1` 이면 Focal Tversky (Abraham & Khan 2019).
  논문마다 α · β 가 가리키는 쪽이 달라서 인자 이름을 `fp_weight` · `fn_weight` 로 적었다. 단단한 예측에서는 값이 `1 − TP / (TP + a·FP + b·FN)` 의 평균이다.
- `make_criterion` : 위의 것들을 가중 CE 와 엮는다.

모두 (logits [B, C, H, W] float, label [B, H, W] long — 미레이블 `ignore_index`) → 스칼라.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

LOSSES = ("ce", "ce+lovasz", "ce+tversky", "ohem", "ohem+lovasz")


def _lovasz_grad(fg_sorted: torch.Tensor) -> torch.Tensor:
    """오차가 큰 순서로 놓인 정답 (0 / 1, float64) → Jaccard 손실의 Lovász 확장의 gradient."""
    gts = fg_sorted.sum()
    inter = gts - fg_sorted.cumsum(0)
    union = gts + (1.0 - fg_sorted).cumsum(0)
    jac = 1.0 - inter / union
    if jac.numel() > 1:
        jac[1:] = jac[1:] - jac[:-1]
    return jac


def lovasz_softmax(logits: torch.Tensor, label: torch.Tensor, ignore_index: int = -1) -> torch.Tensor:
    c = logits.shape[1]
    prob = F.softmax(logits.float(), dim=1).permute(0, 2, 3, 1).reshape(-1, c)
    lab = label.reshape(-1)
    valid = lab != ignore_index
    prob, lab = prob[valid], lab[valid]
    if lab.numel() == 0:
        return logits.sum() * 0.0
    losses = []
    for k in range(c):
        fg = (lab == k)
        if not bool(fg.any()):
            continue                                        # 이 배치에 없는 클래스는 넣지 않는다
        fgf = fg.to(torch.float64)                          # 화소 수의 누적 합 — float32 는 1,670 만에서 정수를 잃는다
        err = (fgf - prob[:, k].to(torch.float64)).abs()
        err_sorted, perm = torch.sort(err, dim=0, descending=True)
        losses.append(torch.dot(err_sorted, _lovasz_grad(fgf[perm])))
    return torch.stack(losses).mean().to(logits.dtype)


def ohem_cross_entropy(logits: torch.Tensor, label: torch.Tensor, weight: torch.Tensor | None = None,
                       ignore_index: int = -1, thresh: float = 0.7, min_kept: int = 100_000) -> torch.Tensor:
    """어려운 화소만 남긴 CE. 남긴 화소 안에서는 `F.cross_entropy(weight=…)` 와 같은 가중 평균이다."""
    b = logits.shape[0]
    ce = F.cross_entropy(logits, label, ignore_index=ignore_index, reduction="none")       # [B, H, W], 미레이블 = 0
    valid = label != ignore_index
    with torch.no_grad():
        p_gt = torch.exp(-ce)                                                              # 정답 클래스의 확률
        p_valid = p_gt[valid]
        n_keep = min(int(min_kept) * b, p_valid.numel())
        if n_keep == 0:
            return logits.sum() * 0.0
        kth = torch.kthvalue(p_valid, n_keep).values if n_keep < p_valid.numel() else p_valid.max()
        keep = valid & (p_gt <= torch.maximum(kth, torch.as_tensor(thresh, device=kth.device, dtype=kth.dtype)))
    if weight is None:
        return ce[keep].mean()
    w = weight[label.clamp(min=0)] * keep
    return (ce * w).sum() / w.sum().clamp(min=1e-12)


def tversky_loss(logits: torch.Tensor, label: torch.Tensor, ignore_index: int = -1, fp_weight: float = 0.3, fn_weight: float = 0.7,
                 gamma: float = 1.0, eps: float = 1.0) -> torch.Tensor:
    """배치의 유효 화소를 모아 클래스마다 TI_c = (TP + eps) / (TP + fp_weight·FP + fn_weight·FN + eps) 를 구하고 (TP · FP · FN 은 확률의 합 — soft),
    **그 배치에 정답 화소가 있는 클래스의** (1 − TI_c)^gamma 를 평균한다 (Lovász 와 같은 `present` 규칙)."""
    c = logits.shape[1]
    prob = F.softmax(logits.float(), dim=1).permute(0, 2, 3, 1).reshape(-1, c)
    lab = label.reshape(-1)
    valid = lab != ignore_index
    prob, lab = prob[valid], lab[valid]
    if lab.numel() == 0:
        return logits.sum() * 0.0
    p_gt = prob.gather(1, lab[:, None]).squeeze(1).to(torch.float64)
    tp = torch.zeros(c, dtype=torch.float64, device=prob.device).index_add_(0, lab, p_gt)
    psum = prob.sum(0, dtype=torch.float64)
    gsum = torch.bincount(lab, minlength=c).to(torch.float64)
    ti = (tp + eps) / (tp + fp_weight * (psum - tp) + fn_weight * (gsum - tp) + eps)
    present = gsum > 0
    loss = (1.0 - ti[present]).clamp(min=0.0)
    if gamma != 1.0:
        loss = loss.clamp(min=1e-8) ** gamma
    return loss.mean().to(logits.dtype)


def make_criterion(loss: str, class_weights: torch.Tensor | None, ignore_index: int = -1, lovasz_weight: float = 1.0,
                   ohem_thresh: float = 0.7, ohem_min_kept: int = 100_000, tversky_weight: float = 1.0,
                   tversky_fp: float = 0.3, tversky_fn: float = 0.7, tversky_gamma: float = 1.0):
    """(logits, label) → 스칼라. `class_weights=None` 이면 가중치 없는 CE."""
    if loss not in LOSSES:
        raise ValueError(f"loss 는 {LOSSES} 가운데 하나다: {loss!r}")
    use_ohem = loss.startswith("ohem")
    use_lovasz = loss.endswith("+lovasz")
    use_tversky = loss.endswith("+tversky")

    def criterion(logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        if use_ohem:
            out = ohem_cross_entropy(logits, label, class_weights, ignore_index, ohem_thresh, ohem_min_kept)
        else:
            out = F.cross_entropy(logits, label, weight=class_weights, ignore_index=ignore_index)
        if use_lovasz:
            out = out + lovasz_weight * lovasz_softmax(logits, label, ignore_index)
        if use_tversky:
            out = out + tversky_weight * tversky_loss(logits, label, ignore_index, tversky_fp, tversky_fn, tversky_gamma)
        return out
    return criterion


def selftest(device: str = "cpu") -> None:
    g = torch.Generator().manual_seed(0)
    b, c, h, w = 2, 5, 32, 40
    label = torch.randint(0, c, (b, h, w), generator=g)
    label[0, :4] = -1
    # 1) 단단한 예측에서 Lovász-Softmax = 있는 클래스의 (1 − IoU) 평균
    pred = torch.randint(0, c, (b, h, w), generator=g)
    logits = (F.one_hot(pred, c).permute(0, 3, 1, 2).float() * 200.0).to(device)
    val = float(lovasz_softmax(logits, label.to(device)))
    ok = label != -1
    ious = []
    for k in range(c):
        gt, pr = (label == k) & ok, (pred == k) & ok
        if gt.any():
            ious.append(1.0 - float((gt & pr).sum()) / float((gt | pr).sum()))
    ref = sum(ious) / len(ious)
    assert abs(val - ref) < 1e-5, (val, ref)
    # 2) 완벽한 예측 → 0, gradient 가 흐른다
    perfect = (F.one_hot(label.clamp(min=0), c).permute(0, 3, 1, 2).float() * 200.0).to(device)
    assert float(lovasz_softmax(perfect, label.to(device))) < 1e-6
    z = torch.randn(b, c, h, w, generator=g).to(device).requires_grad_(True)
    lovasz_softmax(z, label.to(device)).backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and float(z.grad.abs().sum()) > 0
    assert float(z.grad[0, :, :4].abs().sum()) == 0.0                                  # 미레이블 화소에는 gradient 가 없다
    # 3) OHEM: 다 남기면 (thresh 1 · min_kept 전부) 보통의 CE 와 같다 — 가중치가 있든 없든
    wts = torch.tensor([0.5, 3.0, 9.0, 10.0, 10.0]).to(device)
    zz = torch.randn(b, c, h, w, generator=g).to(device)
    for wt in (None, wts):
        a = float(ohem_cross_entropy(zz, label.to(device), wt, -1, thresh=1.0, min_kept=h * w))
        r = float(F.cross_entropy(zz, label.to(device), weight=wt, ignore_index=-1))
        assert abs(a - r) < 1e-5, (a, r)
    # 4) OHEM: 남기는 화소 수 — 문턱이 아주 낮으면 꼭 min_kept × 장수
    ce = F.cross_entropy(zz, label.to(device), ignore_index=-1, reduction="none")
    kept_mean = float(ohem_cross_entropy(zz, label.to(device), None, -1, thresh=0.0, min_kept=100))
    top = torch.sort(ce[(label != -1).to(device)], descending=True).values[: 100 * b].mean()
    assert abs(kept_mean - float(top)) < 1e-5, (kept_mean, float(top))
    # 5) Tversky: 단단한 예측에서 1 − TP / (TP + a·FP + b·FN) 의 평균 (eps 0), 둘 다 0.5 면 Dice, 완벽한 예측 → 0
    for a, bb in ((0.3, 0.7), (0.5, 0.5), (0.7, 0.3)):
        tv = float(tversky_loss(logits, label.to(device), -1, a, bb, eps=0.0))
        vals = []
        for k in range(c):
            gt, pr = (label == k) & ok, (pred == k) & ok
            if gt.any():
                tp_, fp_, fn_ = float((gt & pr).sum()), float((~gt & pr & ok).sum()), float((gt & ~pr).sum())
                vals.append(1.0 - tp_ / (tp_ + a * fp_ + bb * fn_))
        assert abs(tv - sum(vals) / len(vals)) < 1e-5, (a, bb, tv, sum(vals) / len(vals))
    assert float(tversky_loss(perfect, label.to(device))) < 1e-6
    z2 = torch.randn(b, c, h, w, generator=g).to(device).requires_grad_(True)
    tversky_loss(z2, label.to(device)).backward()
    assert torch.isfinite(z2.grad).all() and float(z2.grad.abs().sum()) > 0 and float(z2.grad[0, :, :4].abs().sum()) == 0.0
    # 6) Tversky 의 방향: 한 클래스를 덜 칠한 예측 (FN) 과 같은 수만큼 더 칠한 예측 (FP) — fn_weight 가 크면 덜 칠한 쪽이 더 큰 손실
    lab2 = torch.zeros(1, 20, 20, dtype=torch.long); lab2[0, 5:15, 5:15] = 1                 # 클래스 1 = 100 화소
    under = torch.zeros_like(lab2); under[0, 5:15, 5:10] = 1                                 # 50 화소를 놓쳤다
    over = lab2.clone(); over[0, 5:15, 15:20] = 1                                            # 50 화소를 더 칠했다
    hard = lambda m: (F.one_hot(m, 2).permute(0, 3, 1, 2).float() * 200.0).to(device)
    k1 = lambda m, a, bb: float(1.0 - _tversky_index(hard(m), lab2.to(device), a, bb)[1])
    assert k1(under, 0.3, 0.7) > k1(over, 0.3, 0.7) and k1(under, 0.7, 0.3) < k1(over, 0.7, 0.3) and abs(k1(under, 0.5, 0.5) - k1(over, 0.5, 0.5)) > 0
    print(f"losses selftest OK ({device}) — Lovász(단단한 예측) {val:.6f} = 1 − IoU 평균 {ref:.6f} · Tversky(0.3, 0.7) 덜 칠함 {k1(under, 0.3, 0.7):.3f} > 더 칠함 {k1(over, 0.3, 0.7):.3f}")


def _tversky_index(logits: torch.Tensor, label: torch.Tensor, fp_weight: float, fn_weight: float) -> torch.Tensor:
    """(자체 점검용) 클래스별 Tversky 지수 — eps 0."""
    c = logits.shape[1]
    prob = F.softmax(logits.float(), dim=1).permute(0, 2, 3, 1).reshape(-1, c).to(torch.float64)
    oh = F.one_hot(label.reshape(-1), c).to(torch.float64)
    tp = (prob * oh).sum(0); fp = (prob * (1 - oh)).sum(0); fn = ((1 - prob) * oh).sum(0)
    return tp / (tp + fp_weight * fp + fn_weight * fn)


if __name__ == "__main__":
    selftest("cpu")
    if torch.cuda.is_available():
        selftest("cuda")
