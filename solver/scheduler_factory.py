"""Exact LR factors used by the selected historical run."""
import math
from torch.optim.lr_scheduler import LambdaLR


def create_scheduler(cfg, optimizer):
    warmup, total = cfg.SOLVER.WARMUP_EPOCHS, cfg.SOLVER.MAX_EPOCHS

    def factor(epoch):
        if epoch < warmup:
            return .01 + .99 * epoch / warmup
        if epoch >= total:
            return .002
        return .002 + .998 * .5 * (1 + math.cos(math.pi * epoch / total))
    return LambdaLR(optimizer, factor)
