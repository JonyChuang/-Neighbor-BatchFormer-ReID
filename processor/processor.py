"""Training and independent single-image retrieval evaluation."""
import csv
import json
import logging
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.cuda import amp
from model.neighbor_memory import NeighborMemory
from loss.cnl import GlobalCNL
from utils.metrics import eval_func


def append_csv(path, row):
    with Path(path).open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


@torch.no_grad()
def evaluate(model, loader, num_query, device):
    model.eval()
    features, pids, cameras = [], [], []
    for images, identity, camera, _ in loader:
        features.append(model(images.to(device)).float().cpu())
        pids.extend(identity)
        cameras.extend(camera)
    features = F.normalize(torch.cat(features), dim=1)
    query, gallery = features[:num_query], features[num_query:]
    distance = query.square().sum(1, keepdim=True) + gallery.square().sum(1)[None, :]
    distance.addmm_(query, gallery.T, beta=1, alpha=-2)
    pids, cameras = np.asarray(pids), np.asarray(cameras)
    cmc, mean_ap = eval_func(distance.numpy(), pids[:num_query], pids[num_query:],
        cameras[:num_query], cameras[num_query:])
    return dict(mAP=float(mean_ap), rank1=float(cmc[0]), rank5=float(cmc[4]), rank10=float(cmc[9]))


def save_checkpoint(path, cfg, model, epoch, metrics):
    # Retrieval needs only the model. This entry trains from SSL and has no resume route.
    torch.save(dict(state_dict=model.state_dict(), epoch=epoch, config=cfg.dump(),
        metrics=metrics, num_classes=model.classifier.out_features,
        mldc_layers=[9, 10, 11, 12], temperature=model.mldc.temperature), path)


def do_train(cfg, model, train_loader, val_loader, optimizer, scheduler, loss_fn, num_query):
    device = torch.device('cuda:0')
    model.to(device)
    output = Path(cfg.OUTPUT_DIR)
    logger = logging.getLogger('transreid')
    entries = train_loader.dataset.entries
    labels, cameras = [r[1] for r in entries], [r[2] for r in entries]
    cnl_memory = GlobalCNL(labels, cameras, gamma=cfg.SOLVER.CNL_GAMMA,
        temperature=cfg.SOLVER.CNL_TEMPERATURE, momentum=cfg.SOLVER.CNL_MOMENTUM).to(device)
    neighbors = NeighborMemory(len(entries), candidate_k=cfg.NEIGHBOR.CANDIDATE_K,
        neighbors=cfg.NEIGHBOR.MAX_NEIGHBORS, warmup_epochs=cfg.NEIGHBOR.WARMUP_EPOCHS,
        block_size=cfg.NEIGHBOR.BLOCK_SIZE, quality_margin=cfg.NEIGHBOR.QUALITY_MARGIN).to(device)
    scaler = amp.GradScaler()
    best_map, step = -1., 0
    for epoch in range(1, cfg.SOLVER.MAX_EPOCHS + 1):
        model.train()
        start = time.monotonic()
        neighbors.refresh_graph(epoch)
        totals = {key: 0. for key in ('loss', 'identity', 'triplet', 'cnl', 'part', 'single_ce', 'augmented_ce')}
        samples = active = support = updates = correct = 0
        for iteration, (images, targets, camera, view, indices) in enumerate(train_loader, 1):
            images, targets = images.to(device), targets.to(device)
            camera, indices = camera.to(device), indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            with amp.autocast():
                result = model(images, indices=indices, neighbor_memory=neighbors, epoch=epoch, step=step)
                supervised, terms = loss_fn(result, targets)
                cnl, stats = cnl_memory(result['unit'], indices, targets, camera)
                loss = supervised + cfg.SOLVER.CNL_WEIGHT * cnl
            if not torch.isfinite(loss).item():
                raise FloatingPointError('Non-finite training objective')
            scaler.scale(loss).backward()
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            applied = scaler.get_scale() >= previous_scale
            neighbors.update(result['raw'], result['parts'], result['quality'], indices, step, applied=applied)
            step += int(applied)
            if applied:
                cnl_memory.update(result['unit'], indices, targets, camera)
            size, valid = len(targets), len(result['augmented_rows'])
            samples += size
            active += valid
            support += result['neighbor_stats']['support_images']
            updates += int(applied)
            correct += int((result['scores'].argmax(1) == targets).sum())
            for key, value in dict(loss=loss.detach(), cnl=cnl.detach(), **terms).items():
                totals[key] += float(value) * (valid if key == 'augmented_ce' else size)
            if iteration == 1 or iteration % cfg.SOLVER.LOG_PERIOD == 0:
                logger.info('Epoch[%d] Iter[%d/%d] loss %.5f ID %.5f Tri %.5f CNL %.5f Part %.5f active %.4f',
                    epoch, iteration, len(train_loader), totals['loss']/samples, totals['identity']/samples,
                    totals['triplet']/samples, totals['cnl']/samples, totals['part']/samples, active/samples)
        row = dict(epoch=epoch, **{k: v/max(active if k == 'augmented_ce' else samples, 1)
                                  for k, v in totals.items()},
            accuracy=correct/samples, neighbor_active_fraction=active/samples,
            neighbor_mean_count=support/max(active, 1), optimizer_updates=updates,
            seconds=time.monotonic()-start, lr=optimizer.param_groups[0]['lr'])
        append_csv(output/'training.csv', row)
        append_csv(output/'layer_weights.csv', dict(epoch=epoch,
            **{f'layer_{i}': float(w) for i, w in enumerate(model.mldc.normalized_weights().detach(), 1)}))
        scheduler.step()
        metrics = None
        if epoch % cfg.SOLVER.EVAL_PERIOD == 0 or epoch == cfg.SOLVER.MAX_EPOCHS:
            metrics = evaluate(model, val_loader, num_query, device)
            append_csv(output/'evaluation.csv', dict(epoch=epoch, **metrics))
            logger.info('Validation epoch %d: mAP %.4f%% Rank-1 %.4f%%', epoch, 100*metrics['mAP'], 100*metrics['rank1'])
            if metrics['mAP'] > best_map:
                best_map = metrics['mAP']
                save_checkpoint(output/'transformer_best.pth', cfg, model, epoch, metrics)
                (output/'best_metrics.json').write_text(json.dumps(dict(epoch=epoch, **metrics), indent=2), encoding='utf-8')
        if epoch % cfg.SOLVER.CHECKPOINT_PERIOD == 0 or epoch == cfg.SOLVER.MAX_EPOCHS:
            save_checkpoint(output/f'transformer_{epoch}.pth', cfg, model, epoch, metrics)


def do_inference(model, val_loader, num_query, device):
    model.to(device)
    return evaluate(model, val_loader, num_query, device)
