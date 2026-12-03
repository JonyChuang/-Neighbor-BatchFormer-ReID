"""Lightweight per-part physical quality score (NOT HFER).

Splits the image vertically into 3 horizontal body parts (head/torso/legs) and
scores each part by a mix of brightness and gray-level entropy. Dark / collapsed
parts get low scores, clear textured parts get high scores. The sqrt on
brightness stretches the dark range so night images are not squeezed into a
narrow band. Scores are detached statistics in (0.05, 0.95); no grad, no params.
"""
import math
import torch


@torch.no_grad()
def part_quality(images, mean, std, bins=32):
    """images: normalized [N,3,H,W]. mean/std: broadcastable [1,3,1,1] buffers.

    Returns quality [N,3] in (0.05,0.95), ordered head/torso/legs.
    """
    x = (images.float() * std + mean).clamp_(0., 1.)      # back to [0,1]
    gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]   # [N,H,W]
    n, h, w = gray.shape
    qs = []
    for b in range(3):
        region = gray[:, h * b // 3: h * (b + 1) // 3]     # [N,hb,W]
        brightness = region.mean(dim=(1, 2))               # [N]
        flat = region.reshape(n, -1)
        idx = (flat * bins).long().clamp_(0, bins - 1)
        hist = torch.zeros(n, bins, device=gray.device, dtype=torch.float32)
        hist.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float32))
        p = hist / hist.sum(1, keepdim=True).clamp_min(1.)
        entropy = -(p * (p + 1e-8).log()).sum(1) / math.log(bins)  # [0,1]
        q = 0.6 * brightness.sqrt() + 0.4 * entropy
        qs.append(q.clamp_(0.05, 0.95))
    return torch.stack(qs, dim=1)                          # [N,3]
