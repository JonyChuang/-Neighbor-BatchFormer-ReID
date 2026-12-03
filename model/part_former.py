"""Part-Level Asymmetric Distillation (training only).

For each body part of an anchor, repair it only when (a) the part is dark
(anchor_q < low_thresh) and (b) at least one neighbor offers a clearly cleaner
version of the SAME part (neighbor_q > anchor_q + margin). A shared cross-
attention uses the damaged part as query and the high-quality neighbor parts as
keys/values. The distilled target is the margin-gated mean of those neighbor
parts (detached). Inference never runs this module.
"""
import torch
from torch import nn


class PartFormer(nn.Module):
    def __init__(self, dim=768, heads=4, dropout=0.1, margin=0.08, low_thresh=0.3):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.margin = float(margin)
        self.low_thresh = float(low_thresh)

    def forward(self, anchor_parts, part_context, padding, anchor_q, neighbor_q):
        """anchor_parts [A,3,D]; part_context [A,K,3,D] (detached);
        padding [A,K] True=pad; anchor_q [A,3]; neighbor_q [A,K,3].

        Returns (repaired [M,D], teacher [M,D]) or None when nothing to repair.
        """
        a, k, b, d = part_context.shape
        ctx = part_context.permute(0, 2, 1, 3).reshape(a * b, k, d)   # [A*3,K,D]
        nq = neighbor_q.permute(0, 2, 1).reshape(a * b, k)            # [A*3,K]
        aq = anchor_q.reshape(a * b)                                  # [A*3]
        ap = anchor_parts.reshape(a * b, d)                           # [A*3,D]
        pad = padding.unsqueeze(1).expand(a, b, k).reshape(a * b, k)  # [A*3,K]
        # Direction-3 margin gate: only clearly cleaner same-part neighbors teach.
        teacher_valid = (~pad) & (nq > aq[:, None] + self.margin)     # [A*3,K]
        need = (aq < self.low_thresh) & teacher_valid.any(1)          # [A*3]
        if not bool(need.any()):
            return None
        query = ap[need].unsqueeze(1)                                 # [M,1,D]
        kv = ctx[need]                                                # [M,K,D]
        key_padding = ~teacher_valid[need]                            # [M,K] True=ignore
        out, _ = self.attn(query, kv, kv, key_padding_mask=key_padding, need_weights=False)
        repaired = out.squeeze(1)                                     # [M,D]
        w = teacher_valid[need].to(kv.dtype).unsqueeze(-1)            # [M,K,1]
        teacher = (kv * w).sum(1) / w.sum(1).clamp_min(1e-6)          # [M,D]
        return repaired, teacher.detach()
