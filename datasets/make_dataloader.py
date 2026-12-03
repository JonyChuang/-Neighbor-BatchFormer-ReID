"""Night600/NightReID splits, original PK sampler and indexed training images."""
import hashlib
import json
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T
from .bases import ImageDataset
from .night600 import Night600
from .nightreid import NightReID
from .sampler import RandomIdentitySampler
from .random_erasing import RandomErasing

EXPECTED_SPLITS = {'night600': (14462, 2180, 14351, 300),
                   'nightreid': (15514, 1394, 26111, 500)}


class IndexedTrainingDataset(ImageDataset):
    def __init__(self, entries, transform):
        super().__init__(entries, transform)
        self.entries = list(entries)
        self.fingerprint = hashlib.sha256(json.dumps(
            [(str(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in self.entries],
            ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()

    def __getitem__(self, index):
        image, pid, camera, view, _ = super().__getitem__(index)
        return image, pid, camera, view, index


def train_collate_fn(batch):
    images, *metadata = zip(*batch)
    return (torch.stack(images), *[torch.tensor(values, dtype=torch.long) for values in metadata])


def val_collate_fn(batch):
    images, pids, cameras, views, paths = zip(*batch)
    return torch.stack(images), pids, cameras, paths


def make_dataloader(cfg, training=True, check_split=True):
    dataset_class = {'night600': Night600, 'nightreid': NightReID}[cfg.DATASETS.NAMES]
    dataset = dataset_class(root=cfg.DATASETS.ROOT_DIR)
    observed = (len(dataset.train), len(dataset.query), len(dataset.gallery), dataset.num_train_pids)
    if training and check_split and observed != EXPECTED_SPLITS[cfg.DATASETS.NAMES]:
        raise ValueError(f'Unexpected {cfg.DATASETS.NAMES} split: {observed}, expected {EXPECTED_SPLITS[cfg.DATASETS.NAMES]}')
    val_transform = T.Compose([T.Resize(cfg.INPUT.SIZE_TEST), T.ToTensor(),
        T.Normalize(cfg.INPUT.PIXEL_MEAN, cfg.INPUT.PIXEL_STD)])
    val_loader = DataLoader(ImageDataset(dataset.query + dataset.gallery, val_transform),
        batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False,
        num_workers=cfg.DATALOADER.NUM_WORKERS, collate_fn=val_collate_fn)
    train_loader = None
    if training:
        train_transform = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            T.RandomHorizontalFlip(cfg.INPUT.PROB), T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN), T.ToTensor(),
            T.Normalize(cfg.INPUT.PIXEL_MEAN, cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu')])
        train_loader = DataLoader(IndexedTrainingDataset(dataset.train, train_transform),
            batch_size=cfg.SOLVER.IMS_PER_BATCH,
            sampler=RandomIdentitySampler(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE),
            num_workers=cfg.DATALOADER.NUM_WORKERS, collate_fn=train_collate_fn)
    return train_loader, val_loader, len(dataset.query), dataset.num_train_pids
