"""ViT-Base/ICS + MLDC + shared BNNeck + training-only neighbor BatchFormer
and training-only Part-Level Asymmetric Distillation."""
import torch
from torch import nn
from torch.nn import functional as F
from .backbones.vit_pytorch import vit_base_patch16_224_TransReID
from .mldc import MLDC
from .batchformer import BatchFormer
from .part_former import PartFormer
from .part_quality import part_quality


class MLDCReID(nn.Module):
    def __init__(self, cfg, num_classes, initialize=True):
        super().__init__()
        self.mldc = MLDC(cfg.MODEL.MLDC_TEMPERATURE)
        self.base = vit_base_patch16_224_TransReID(
            img_size=cfg.INPUT.SIZE_TRAIN, stride_size=[16, 16],
            camera=0, view=0, stem_conv=True, sie_xishu=3.0,
            drop_path_rate=cfg.MODEL.DROP_PATH, drop_rate=cfg.MODEL.DROP_OUT,
            attn_drop_rate=cfg.MODEL.ATT_DROP_RATE)
        if initialize:
            self.base.load_param(cfg.MODEL.PRETRAIN_PATH, cfg.MODEL.PRETRAIN_HW_RATIO)
        # These original backbone layers retain their state keys but are not used by MLDC.
        for module in (self.base.norm, self.base.fc, self.base.gem):
            module.requires_grad_(False)
        self.num_y = self.base.patch_embed.num_y
        self.num_x = self.base.patch_embed.num_x
        self.register_buffer('pixel_mean', torch.tensor(cfg.INPUT.PIXEL_MEAN).view(1, 3, 1, 1))
        self.register_buffer('pixel_std', torch.tensor(cfg.INPUT.PIXEL_STD).view(1, 3, 1, 1))
        self.bottleneck = nn.BatchNorm1d(768)
        nn.init.ones_(self.bottleneck.weight)
        nn.init.zeros_(self.bottleneck.bias)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(768, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)
        self.dropout = nn.Dropout(cfg.MODEL.DROPOUT_RATE)
        with torch.random.fork_rng(devices=[]):
            self.batchformer = BatchFormer(768, cfg.BATCHFORMER.HEADS, cfg.BATCHFORMER.DROPOUT)
            self.partformer = PartFormer(768, heads=cfg.BATCHFORMER.HEADS, dropout=0.1,
                margin=cfg.MODEL.PART_MARGIN, low_thresh=cfg.MODEL.PART_LOW_THRESH)

    def part_pool(self, patch):
        """patch [N,P,D] -> [N,3,D] by vertically splitting the H'xW' grid into
        head/torso/legs bands and mean-pooling each band."""
        n, p, d = patch.shape
        grid = patch.transpose(1, 2).reshape(n, d, self.num_y, self.num_x)
        parts = []
        for b in range(3):
            y0, y1 = self.num_y * b // 3, self.num_y * (b + 1) // 3
            parts.append(grid[:, :, y0:y1].mean(dim=(2, 3)))
        return torch.stack(parts, dim=1)

    def forward(self, images, indices=None, neighbor_memory=None, epoch=None, step=0):
        cls_layers, patch = self.base(images)
        mixed = self.mldc(cls_layers)
        if not self.training:
            return self.bottleneck(mixed)
        parts = self.part_pool(patch)                                    # [N,3,D]
        quality = part_quality(images, self.pixel_mean, self.pixel_std)  # [N,3]
        rows, context, padding, stats, part_context, neighbor_q = neighbor_memory.select(indices, epoch, step)
        augmented = (self.batchformer(mixed[rows], context, padding) if len(rows)
                     else mixed.new_empty((0, 768)))
        part_distill = (self.partformer(parts[rows], part_context, padding, quality[rows], neighbor_q)
                        if len(rows) else None)
        # Cache support tokens never enter BN. Only N originals + M augmented anchors do.
        neck = self.bottleneck(torch.cat((mixed, augmented), dim=0))
        scores = self.classifier(self.dropout(neck))
        return dict(scores=scores[:len(mixed)], augmented_scores=scores[len(mixed):],
            augmented_rows=rows, raw=mixed, unit=F.normalize(neck[:len(mixed)].float(), dim=1),
            neighbor_stats=stats, parts=parts, quality=quality, part_distill=part_distill)


def make_model(cfg, num_class, initialize=True):
    return MLDCReID(cfg, num_class, initialize)
