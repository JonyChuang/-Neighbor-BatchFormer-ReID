from .defaults import _C as cfg


def load_config(path, opts=()):
    config = cfg.clone()
    config.merge_from_file(path)
    config.merge_from_list(list(opts))
    if config.DATASETS.NAMES not in ('night600', 'nightreid'):
        raise ValueError('Choose night600 or nightreid')
    if list(config.INPUT.SIZE_TRAIN) != list(config.INPUT.SIZE_TEST):
        raise ValueError('Train and test sizes must match the positional embedding')
    if (config.SOLVER.IMS_PER_BATCH % config.DATALOADER.NUM_INSTANCE
            or config.SOLVER.IMS_PER_BATCH // config.DATALOADER.NUM_INSTANCE < 2):
        raise ValueError('PK batches require at least two identities and equal instances')
    config.freeze()
    return config
