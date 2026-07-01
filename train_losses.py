# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# def _l1_loss(pred, target, mask):
#     """Plain masked L1 (Eq. 6 / Eq. 8). Inputs are already in normalized disparity space."""
#     diff = (pred - target).abs()
#     valid = mask & torch.isfinite(diff)
#     if not valid.any():
#         return pred.sum() * 0
#     return diff[valid].mean()


# class DepthCompletionLoss(nn.Module):
#     """
#     Ltotal = λ1·Lssi + λ2·Lgm + λ3·Lanchor + λ4·Lr-ssim   (paper Eq. 10)
#     Default weights: all 0.5 (paper C.3).
#     Inputs must be in normalized relative-depth (disparity) space.
#     """
#     def __init__(self, w_ssi=0.5, w_gm=0.5, w_anchor=0.5, w_rssim=0.5, disable_rssim=False):
#         super().__init__()
#         self.w_ssi    = w_ssi
#         self.w_gm     = w_gm
#         self.w_anchor = w_anchor
#         self.w_rssim  = w_rssim
#         self.disable_rssim = disable_rssim

#     def forward(self, pred, gt_dense, gt_sparse, dense_mask, sparse_mask):
#         mask_d = dense_mask.bool()  & torch.isfinite(pred) & torch.isfinite(gt_dense)
#         mask_s = sparse_mask.bool() & torch.isfinite(pred) & torch.isfinite(gt_sparse)

#         # ── Lssi: plain L1 on dense GT (Eq. 6) ───────────────────────────
#         l_ssi = _l1_loss(pred, gt_dense, mask_d)

#         # ── Lgm: gradient matching on dense GT (Eq. 7) ───────────────────
#         def grad_loss(p, t, m):
#             dx_p = p[:, :, :, 1:] - p[:, :, :, :-1]
#             dx_t = t[:, :, :, 1:] - t[:, :, :, :-1]
#             dy_p = p[:, :, 1:, :] - p[:, :, :-1, :]
#             dy_t = t[:, :, 1:, :] - t[:, :, :-1, :]
#             mx = m[:, :, :, 1:] & m[:, :, :, :-1]
#             my = m[:, :, 1:, :] & m[:, :, :-1, :]
#             lx = (dx_p - dx_t).abs()[mx].mean() if mx.any() else pred.sum() * 0
#             ly = (dy_p - dy_t).abs()[my].mean() if my.any() else pred.sum() * 0
#             return lx + ly
#         l_gm = grad_loss(pred, gt_dense, mask_d)

#         # ── Lanchor: L1 on sparse anchors only (Eq. 8) ───────────────────
#         l_anchor = _l1_loss(pred, gt_sparse, mask_s)

#         # ── Lr-ssim: relative structure SSIM (Eq. 9) ─────────────────────
#         # Formula: 1 - (2·σ_{pt} + C) / (σ²_p + σ²_t + C)
#         # Operates directly on normalized disparity, no log transform.
#         def rssim_loss(p, t, m):
#             k, pad = 11, 5
#             mu_p  = F.avg_pool2d(p,    k, 1, pad)
#             mu_t  = F.avg_pool2d(t,    k, 1, pad)
#             sig2_p = F.avg_pool2d(p * p, k, 1, pad) - mu_p * mu_p
#             sig2_t = F.avg_pool2d(t * t, k, 1, pad) - mu_t * mu_t
#             sig_pt = F.avg_pool2d(p * t, k, 1, pad) - mu_p * mu_t
#             C = 1e-4
#             rssim = (2 * sig_pt + C) / (sig2_p + sig2_t + C)
#             vm = m if m.shape == rssim.shape else \
#                  F.interpolate(m.float(), rssim.shape[2:], mode='nearest').bool()
#             return (1 - rssim[vm]).mean() if vm.any() else pred.sum() * 0
#         l_rssim = pred.sum() * 0 if self.disable_rssim else rssim_loss(pred, gt_dense, mask_d)

#         total = (self.w_ssi * l_ssi + self.w_gm * l_gm +
#                  self.w_anchor * l_anchor + self.w_rssim * l_rssim)

#         return dict(total=total, ssi=l_ssi, gm=l_gm, anchor=l_anchor, rssim=l_rssim)


import torch
import torch.nn as nn
import torch.nn.functional as F


def _zero_like_loss(pred):
    return pred.sum() * 0.0


def _l1_loss(pred, target, mask):
    """
    Plain masked L1.

    pred / target are already in normalized disparity space.
    Validity must come from explicit masks because normalized values can be negative.
    """
    valid = mask.bool() & torch.isfinite(pred) & torch.isfinite(target)
    if not valid.any():
        return _zero_like_loss(pred)
    return (pred - target).abs()[valid].mean()


class DepthCompletionLoss(nn.Module):
    """
    Ltotal = λ1·Lssi + λ2·Lgm + λ3·Lanchor + λ4·Lr-ssim.

    Inputs:
        pred:       predicted normalized disparity, shape [B,1,H,W]
        gt_dense:   dense GT normalized disparity, shape [B,1,H,W]
        gt_sparse:  sparse GT normalized disparity, shape [B,1,H,W]
        dense_mask: valid dense GT mask, shape [B,1,H,W]
        sparse_mask: valid sparse depth mask, shape [B,1,H,W]

    Important:
        Do NOT infer validity by gt_dense > 0 or gt_sparse > 0.
        Normalized disparity can be negative.
    """
    def __init__(
        self,
        w_ssi=0.5,
        w_gm=0.5,
        w_anchor=0.5,
        w_rssim=0.5,
        disable_rssim=False,
    ):
        super().__init__()
        self.w_ssi = w_ssi
        self.w_gm = w_gm
        self.w_anchor = w_anchor
        self.w_rssim = w_rssim
        self.disable_rssim = disable_rssim

    def forward(self, pred, gt_dense, gt_sparse, dense_mask, sparse_mask, pred_sparse=None):
        if pred_sparse is None:
            pred_sparse = pred

        mask_d = dense_mask.bool() & torch.isfinite(pred) & torch.isfinite(gt_dense)
        mask_s = sparse_mask.bool() & torch.isfinite(pred_sparse) & torch.isfinite(gt_sparse)

        # Eq. 6: dense normalized-disparity supervision
        l_ssi = _l1_loss(pred, gt_dense, mask_d)

        # Eq. 7: gradient matching on dense valid GT
        l_gm = self.grad_loss(pred, gt_dense, mask_d)

        # Eq. 8: sparse anchor supervision
        l_anchor = _l1_loss(pred_sparse, gt_sparse, mask_s)

        # Eq. 9: masked relative structure term
        if self.disable_rssim:
            l_rssim = _zero_like_loss(pred)
        else:
            l_rssim = self.masked_rssim_loss(pred, gt_dense, mask_d)

        total = (
            self.w_ssi * l_ssi
            + self.w_gm * l_gm
            + self.w_anchor * l_anchor
            + self.w_rssim * l_rssim
        )

        return {
            "total": total,
            "ssi": l_ssi,
            "gm": l_gm,
            "anchor": l_anchor,
            "rssim": l_rssim,
        }

    @staticmethod
    def grad_loss(pred, target, mask):
        """
        Masked gradient matching.

        Only pixel pairs where both endpoints are valid participate.
        """
        valid = mask.bool() & torch.isfinite(pred) & torch.isfinite(target)

        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]

        mx = valid[:, :, :, 1:] & valid[:, :, :, :-1]
        my = valid[:, :, 1:, :] & valid[:, :, :-1, :]

        lx = (dx_p - dx_t).abs()[mx].mean() if mx.any() else _zero_like_loss(pred)
        ly = (dy_p - dy_t).abs()[my].mean() if my.any() else _zero_like_loss(pred)

        return lx + ly

    @staticmethod
    def masked_rssim_loss(pred, target, mask):
        """
        Masked relative-structure SSIM.

        Critical fix:
        Invalid target pixels must not enter local avg_pool2d statistics.
        Otherwise invalid gt=0 pixels produce gt_disp=1/eps and contaminate
        nearby valid windows after normalized-disparity conversion.
        """
        valid = mask.bool() & torch.isfinite(pred) & torch.isfinite(target)
        if not valid.any():
            return _zero_like_loss(pred)

        k = 11
        pad = 5
        C = 1e-4

        m = valid.float()
        p = torch.where(valid, pred, torch.zeros_like(pred))
        t = torch.where(valid, target, torch.zeros_like(target))

        # Because avg_pool2d divides by k*k, multiply back to get local sums.
        count = F.avg_pool2d(m, k, stride=1, padding=pad) * (k * k)
        count = count.clamp_min(1.0)

        sum_p = F.avg_pool2d(p, k, stride=1, padding=pad) * (k * k)
        sum_t = F.avg_pool2d(t, k, stride=1, padding=pad) * (k * k)

        mu_p = sum_p / count
        mu_t = sum_t / count

        sum_pp = F.avg_pool2d(p * p, k, stride=1, padding=pad) * (k * k)
        sum_tt = F.avg_pool2d(t * t, k, stride=1, padding=pad) * (k * k)
        sum_pt = F.avg_pool2d(p * t, k, stride=1, padding=pad) * (k * k)

        sig2_p = (sum_pp / count - mu_p * mu_p).clamp_min(0.0)
        sig2_t = (sum_tt / count - mu_t * mu_t).clamp_min(0.0)
        sig_pt = sum_pt / count - mu_p * mu_t

        rssim = (2.0 * sig_pt + C) / (sig2_p + sig2_t + C)
        rssim = torch.clamp(rssim, -1.0, 1.0)

        # Center pixel must be valid. Also require at least 4 valid pixels in local window.
        center_valid = valid & (count >= 4.0)
        if not center_valid.any():
            return _zero_like_loss(pred)

        return (1.0 - rssim[center_valid]).mean()


class RampMetricLoss(nn.Module):
    """
    Optional Phase 1 RAMP-DC metric losses.

    These losses operate in metric disparity space and are intended to be added
    on top of the original normalized-disparity Any2Full objective.
    """

    def __init__(
        self,
        w_metric_disp=0.0,
        w_metric_anchor=0.0,
        w_align_anchor=0.0,
    ):
        super().__init__()
        self.w_metric_disp = float(w_metric_disp)
        self.w_metric_anchor = float(w_metric_anchor)
        self.w_align_anchor = float(w_align_anchor)

    def forward(
        self,
        model_out,
        gt_depth,
        gt_disp,
        gt_valid,
        sparse_depth,
        sparse_disp,
        sparse_valid,
    ):
        ref = model_out.get("p_final", None)
        if ref is None:
            ref = model_out["disparity_pre"]

        p_final = model_out.get("p_final", None)
        p_align = model_out.get("p_align", None)

        zero = _zero_like_loss(ref)
        if p_final is None:
            return {
                "metric_total": zero,
                "metric_disp": zero,
                "metric_anchor": zero,
                "align_anchor": zero,
            }

        dense_valid = gt_valid.bool() & torch.isfinite(p_final) & torch.isfinite(gt_disp)
        sparse_valid = sparse_valid.bool() & torch.isfinite(p_final) & torch.isfinite(sparse_disp)

        metric_disp = _l1_loss(p_final, gt_disp, dense_valid)
        metric_anchor = _l1_loss(p_final, sparse_disp, sparse_valid)

        if p_align is None:
            align_anchor = zero
        else:
            align_valid = sparse_valid & torch.isfinite(p_align)
            align_anchor = _l1_loss(p_align, sparse_disp, align_valid)

        total = (
            self.w_metric_disp * metric_disp
            + self.w_metric_anchor * metric_anchor
            + self.w_align_anchor * align_anchor
        )

        return {
            "metric_total": total,
            "metric_disp": metric_disp,
            "metric_anchor": metric_anchor,
            "align_anchor": align_anchor,
        }
