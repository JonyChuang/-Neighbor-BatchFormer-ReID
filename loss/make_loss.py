"""Weighted original/augmented CE, pre-BN batch-hard soft-margin Triplet, and a
part-level asymmetric distillation term (repaired dark parts -> clean parts)."""
import math
import torch
from torch.nn import functional as F
from .triplet_loss import euclidean_dist, hard_example_mining


def make_loss(cfg):
    single = cfg.BATCHFORMER.SINGLE_CE_WEIGHT
    augmented = cfg.BATCHFORMER.AUGMENTED_CE_WEIGHT
    if not all(math.isfinite(x) and x >= 0 for x in (single, augmented)) or single + augmented <= 0:
        raise ValueError('CE weights must be finite, nonnegative and not both zero')
    part_weight = float(cfg.SOLVER.PART_WEIGHT)

    def loss_fn(output, labels):
        with torch.autocast(device_type=output['raw'].device.type, enabled=False):
            scores, raw = output['scores'].float(), output['raw'].float()
            single_ce = F.cross_entropy(scores, labels)
            aug_ce = (F.cross_entropy(output['augmented_scores'].float(), labels[output['augmented_rows']])
                      if len(output['augmented_rows']) else scores.sum() * 0.)
            identity = single * single_ce + augmented * aug_ce
            positive, negative = hard_example_mining(euclidean_dist(raw, raw), labels)
            triplet = F.softplus(positive - negative).mean()
            part = output.get('part_distill')
            if part_weight > 0. and part is not None:
                repaired, teacher = part
                part_loss = (1. - F.cosine_similarity(repaired.float(), teacher.float(), dim=1)).mean()
            else:
                part_loss = raw.new_zeros(())
            loss = identity + triplet + part_weight * part_loss
            return loss, dict(identity=identity.detach(), triplet=triplet.detach(),
                part=part_loss.detach(), single_ce=single_ce.detach(), augmented_ce=aug_ce.detach())
    return loss_fn
