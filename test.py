"""Evaluate an experiment checkpoint using independent single-image descriptors."""
import argparse
import json
import os
from pathlib import Path
from config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config_file', default='configs/Night600/vit_base_ics_mldc_cnl_neighbor.yml')
    parser.add_argument('opts', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cfg = load_config(args.config_file, args.opts)
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID
    import torch
    from datasets import make_dataloader
    from model import make_model
    from processor import do_inference
    if not cfg.TEST.WEIGHT:
        raise ValueError('Specify TEST.WEIGHT with the trained checkpoint path')
    _, val_loader, num_query, num_classes = make_dataloader(cfg, training=False)
    model = make_model(cfg, num_classes, initialize=False)
    checkpoint = torch.load(cfg.TEST.WEIGHT, map_location='cpu', weights_only=False)
    if 'temperature' in checkpoint and checkpoint['temperature'] != cfg.MODEL.MLDC_TEMPERATURE:
        raise ValueError('Checkpoint MLDC temperature differs from configuration')
    if checkpoint.get('mldc_layers', [9, 10, 11, 12]) != [9, 10, 11, 12]:
        raise ValueError('Checkpoint must use CLS9-12')
    model.load_state_dict(checkpoint.get('state_dict', checkpoint), strict=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    metrics = do_inference(model, val_loader, num_query, device)
    output = Path(cfg.OUTPUT_DIR)/'evaluation'
    output.mkdir(parents=True, exist_ok=True)
    result = dict(checkpoint=str(Path(cfg.TEST.WEIGHT)), epoch=checkpoint.get('epoch'), **metrics)
    (output/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    for key, value in metrics.items():
        print(f'{key}: {100*value:.4f}%')


if __name__ == '__main__':
    main()
