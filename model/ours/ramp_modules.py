import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableMetricAlignment(nn.Module):
    """
    Closed-form weighted affine alignment from raw disparity prior to metric
    sparse-disparity evidence.

    For each image, solve:
        min_{a,b} sum_i w_i * (a * p_i + b - s_i)^2
    where s_i = 1 / sparse_depth_i at valid sparse anchors.
    """

    def __init__(self, eps=1e-6, min_points=2):
        super().__init__()
        self.eps = float(eps)
        self.min_points = int(min_points)

    def forward(self, pred_disp, sparse_depth, sparse_mask, weight=None):
        if pred_disp.ndim != 4 or pred_disp.shape[1] != 1:
            raise ValueError(f"pred_disp must be [B,1,H,W], got {tuple(pred_disp.shape)}")
        if sparse_depth.shape != pred_disp.shape:
            raise ValueError(
                f"sparse_depth shape {tuple(sparse_depth.shape)} must match pred_disp {tuple(pred_disp.shape)}"
            )
        if sparse_mask.shape != pred_disp.shape:
            raise ValueError(
                f"sparse_mask shape {tuple(sparse_mask.shape)} must match pred_disp {tuple(pred_disp.shape)}"
            )
        if weight is not None and weight.shape != pred_disp.shape:
            raise ValueError(
                f"weight shape {tuple(weight.shape)} must match pred_disp {tuple(pred_disp.shape)}"
            )

        eps_t = pred_disp.new_tensor(self.eps)
        valid = (
            (sparse_mask > 0)
            & torch.isfinite(pred_disp)
            & torch.isfinite(sparse_depth)
            & (sparse_depth > eps_t)
        )
        sparse_disp = torch.where(
            valid,
            1.0 / sparse_depth.clamp_min(self.eps),
            torch.zeros_like(sparse_depth),
        )

        if weight is None:
            w = valid.to(dtype=pred_disp.dtype)
        else:
            w = torch.where(valid, weight.to(dtype=pred_disp.dtype).clamp_min(0.0), torch.zeros_like(pred_disp))

        x = torch.where(valid, pred_disp, torch.zeros_like(pred_disp))
        y = sparse_disp
        reduce_dims = (1, 2, 3)

        point_count = valid.flatten(1).sum(dim=1)
        sw = w.sum(dim=reduce_dims)
        sx = (w * x).sum(dim=reduce_dims)
        sy = (w * y).sum(dim=reduce_dims)
        sxx = (w * x * x).sum(dim=reduce_dims)
        sxy = (w * x * y).sum(dim=reduce_dims)

        den = sxx * sw - sx * sx
        fit_ok = (point_count >= self.min_points) & torch.isfinite(den) & (den.abs() > self.eps)

        den_safe = torch.where(den.abs() > self.eps, den, torch.ones_like(den))
        a_fit = (sxy * sw - sx * sy) / den_safe
        b_fit = (sxx * sy - sx * sxy) / den_safe

        a = torch.where(fit_ok, a_fit, torch.ones_like(a_fit))
        b = torch.where(fit_ok, b_fit, torch.zeros_like(b_fit))

        a_map = a.view(-1, 1, 1, 1)
        b_map = b.view(-1, 1, 1, 1)
        p_align = a_map * pred_disp + b_map

        before = self._masked_l1(pred_disp, sparse_disp, valid)
        after = self._masked_l1(p_align, sparse_disp, valid)

        info = {
            "a": a,
            "b": b,
            "fit_ok": fit_ok,
            "anchor_count": point_count.to(dtype=pred_disp.dtype),
            "anchor_residual_before": before,
            "anchor_residual_after": after,
        }
        return p_align, sparse_disp, info

    @staticmethod
    def _masked_l1(pred, target, valid):
        diff = torch.where(valid, (pred - target).abs(), torch.zeros_like(pred))
        denom = valid.flatten(1).sum(dim=1).clamp_min(1).to(dtype=pred.dtype)
        return diff.flatten(1).sum(dim=1) / denom


class DensityAwareFRP(nn.Module):
    """
    Inference-only screened residual projection in disparity space.

    DMA gives a global metric disparity p_align. FRP uses sparse residuals
    around LiDAR anchors, screens the correction by local sparse density, and
    keeps the update bounded.
    """

    def __init__(
        self,
        iters=2,
        lam=0.2,
        mu=0.05,
        tau=2.0,
        gamma_max=0.25,
        residual_clip=0.05,
        density_kernel=5,
        eps=1e-6,
    ):
        super().__init__()
        self.iters = int(iters)
        self.lam = float(lam)
        self.mu = float(mu)
        self.tau = float(tau)
        self.gamma_max = float(gamma_max)
        self.residual_clip = float(residual_clip)
        self.density_kernel = int(density_kernel)
        self.eps = float(eps)

    def forward(self, p_align, sparse_disp, sparse_mask, max_depth=80.0):
        if p_align.ndim != 4 or p_align.shape[1] != 1:
            raise ValueError(f"p_align must be [B,1,H,W], got {tuple(p_align.shape)}")
        if sparse_disp.shape != p_align.shape:
            raise ValueError(
                f"sparse_disp shape {tuple(sparse_disp.shape)} must match p_align {tuple(p_align.shape)}"
            )
        if sparse_mask.shape != p_align.shape:
            raise ValueError(
                f"sparse_mask shape {tuple(sparse_mask.shape)} must match p_align {tuple(p_align.shape)}"
            )

        valid = (
            (sparse_mask > 0)
            & torch.isfinite(p_align)
            & torch.isfinite(sparse_disp)
        )
        valid_f = valid.to(dtype=p_align.dtype)

        residual = torch.where(valid, sparse_disp - p_align, torch.zeros_like(p_align))
        if self.residual_clip > 0:
            residual = residual.clamp(-self.residual_clip, self.residual_clip)

        k = max(1, self.density_kernel)
        pad = k // 2
        density = F.avg_pool2d(valid_f, kernel_size=k, stride=1, padding=pad) * float(k * k)
        gamma = density / (density + self.tau + self.eps)
        gamma = gamma.clamp(min=0.0, max=self.gamma_max)

        delta = torch.zeros_like(p_align)
        lam = p_align.new_tensor(max(self.lam, 0.0))
        mu = p_align.new_tensor(max(self.mu, 0.0))
        eps = p_align.new_tensor(self.eps)
        for _ in range(max(0, self.iters)):
            smooth = F.avg_pool2d(delta, kernel_size=3, stride=1, padding=1)
            numerator = lam * smooth + mu * valid_f * residual
            denominator = lam + mu * valid_f + eps
            delta = numerator / denominator

        min_metric_disp = 1.0 / float(max_depth)
        p_final = (p_align + gamma * delta).clamp_min(min_metric_disp)
        info = {
            "residual": residual,
            "density": density,
            "gamma": gamma,
            "delta": delta,
        }
        return p_final, info
