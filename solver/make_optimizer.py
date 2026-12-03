import torch


def make_optimizer(cfg, model):
    groups = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        bias = 'bias' in name
        lr = cfg.SOLVER.BASE_LR * (cfg.SOLVER.BIAS_LR_FACTOR if bias else 1.)
        if name.startswith(('bottleneck.', 'classifier.')):
            lr *= cfg.SOLVER.MLDC_HEAD_LR_FACTOR
        decay = cfg.SOLVER.WEIGHT_DECAY_BIAS if bias else cfg.SOLVER.WEIGHT_DECAY
        groups.append(dict(params=[parameter], lr=lr, weight_decay=decay))
    return torch.optim.SGD(groups, momentum=cfg.SOLVER.MOMENTUM)
