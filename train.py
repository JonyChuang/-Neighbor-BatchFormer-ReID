"""Train MLDC+CNL with cached reciprocal-neighbor BatchFormer on one GPU."""
import argparse
import json
import os
import random
from pathlib import Path
from config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config_file', default='configs/Night600/vit_base_ics_mldc_cnl_neighbor.yml')
    parser.add_argument('opts', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cfg = load_config(args.config_file, args.opts)
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID
    import numpy as np
    import torch
    from datasets import make_dataloader
    from model import make_model
    from loss import make_loss
    from solver import make_optimizer, create_scheduler
    from processor import do_train
    from utils.logger import setup_logger
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires a CUDA GPU')
    if not Path(cfg.MODEL.PRETRAIN_PATH).is_file():
        raise FileNotFoundError(cfg.MODEL.PRETRAIN_PATH)
    output = Path(cfg.OUTPUT_DIR)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose an empty OUTPUT_DIR for a new run')
    random.seed(cfg.SOLVER.SEED)
    np.random.seed(cfg.SOLVER.SEED)
    torch.manual_seed(cfg.SOLVER.SEED)
    torch.cuda.manual_seed_all(cfg.SOLVER.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train_loader, val_loader, num_query, num_classes = make_dataloader(cfg)
    model = make_model(cfg, num_classes).to(torch.device('cuda:0'))
    loss_fn = make_loss(cfg)
    optimizer = make_optimizer(cfg, model)
    scheduler = create_scheduler(cfg, optimizer)
    output.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output)
    logger.info('Config:\n%s', cfg)
    (output/'config.yml').write_text(cfg.dump(), encoding='utf-8')
    metadata = dict(dataset=cfg.DATASETS.NAMES, training_images=len(train_loader.dataset),
        training_identities=num_classes, num_query=num_query, num_gallery=len(val_loader.dataset)-num_query,
        dataset_fingerprint=train_loader.dataset.fingerprint, seed=cfg.SOLVER.SEED,
        single_ce_weight=cfg.BATCHFORMER.SINGLE_CE_WEIGHT,
        augmented_ce_weight=cfg.BATCHFORMER.AUGMENTED_CE_WEIGHT,
        torch_version=torch.__version__, config=cfg.dump())
    (output/'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    do_train(cfg, model, train_loader, val_loader, optimizer, scheduler, loss_fn, num_query)


if __name__ == '__main__':
    main()
