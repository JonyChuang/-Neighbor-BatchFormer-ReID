# MLDC + CNL + Neighbor BatchFormer（优化版）

用于 NightReID / Night600 低光照行人重识别。当前代码保留 ViT-Base/16 + ICS、CLS9–12 的 MLDC 融合、缓存邻居 BatchFormer 和动量 CNL，并增加数据集统计归一化、邻居质量筛选与 PartFormer 局部蒸馏。

## 当前方法

- **MLDC**：对最终 LayerNorm 之前的 CLS9–12 使用 `softmax(w / 0.9)` 融合，输出768维特征。
- **全局邻居增强**：训练图片的 BN 前全局特征构成缓存；每轮建立 reciprocal top-32 图，保留最多8个邻居，再通过全局质量间隔过滤。第21轮起启用增强。
- **局部质量**：按三条水平带近似头部、躯干与腿部，使用 `0.6 * sqrt(brightness) + 0.4 * normalized_entropy` 评分。它是质量代理，不是人体姿态对齐或身份判断。
- **PartFormer**：低质量区域作为 Query，较好邻居的对应区域作为 Key/Value。注意力输出与有效邻居局部特征均值做余弦对齐；邻居和教师目标停止梯度。该损失直接监督 PartFormer 输出，最终检索特征通过共享 Backbone 间接受益。
- **两套记忆库**：邻居库直接覆盖并保存全局/局部特征与质量；CNL 单独保存原路 BN 后单位特征，动量0.2。
- **共享 BN / 分类器**：原路特征和有效增强锚点拼接后执行一次 BN。局部 PartFormer 输出不进入分类器。
- **单图检索**：`ViT -> MLDC -> BNNeck -> L2`，不访问缓存，不执行 BatchFormer、PartFormer 或 CNL。

NightReID 总损失：

```text
0.75 * CE_original + 0.5 * CE_augmented + Triplet(F)
+ 0.1 * CNL + PART_WEIGHT * PartLoss
```

## 目录

```text
config/       默认参数及YACS加载
configs/      NightReID、Night600配置
model/        ViT、MLDC、BatchFormer、PartFormer和邻居缓存
loss/         CE/Triplet/局部蒸馏与独立CNL
processor/    训练和单图检索
solver/       SGD和学习率调度
datasets/    数据加载、PK采样和增强
tools/       训练集像素均值/标准差统计
reference/    历史结果与本次已核实的优化实验记录
train.py      训练入口
test.py       测试入口
```

## 环境与数据

建议使用匹配的 PyTorch 2.4.1 / torchvision 0.19.1，其他依赖见 `requirements.txt`。训练需要CUDA GPU。

```bash
pip install -r requirements.txt
```

按数据集许可申请数据，保留原始图片文件名：

```text
data/
├── NightReID/
│   ├── bounding_box_train/
│   ├── query/
│   └── bounding_box_test/
└── night600/
    ├── bounding_box_train/
    ├── query/
    └── bounding_box_test/
pretrain_model/
└── vit_base_ics_cfs_lup.pth
```

ViT-B/16 + ICS 的 SSL 预训练权重从 [TransReID-SSL](https://github.com/damo-cv/TransReID-SSL) 获取。数据集和权重不包含在仓库内。

默认检索划分：

| 数据集 | 训练图像 / 身份 | Query | Gallery |
|---|---:|---:|---:|
| NightReID | 15514 / 500 | 1394 | 26111 |
| Night600 | 14462 / 300 | 2180 | 14351 |

## 当前配置与实验结果

本次代码取自服务器 `MLDC_CNL_NeighborBatchFormer_clean` 的2026-12-03快照。
配置文件保留服务器当时的实际参数和路径，便于对应原实验；下载后应按下方命令覆盖本机数据、预训练和输出路径。

NightReID 当前配置为：全局质量门槛 **0.06**、Part损失权重 **0.25**、BatchFormer dropout **0.3**、P16K4、seed1234、SGD基础LR4e-4、120轮。局部低质量阈值0.3、局部质量间隔0.08。**当前默认配置没有在这里宣称新的已验证指标。**

下列是已核对日志的两次优化版本实验，配置不同于当前默认快照：

| 实验 | 全局质量门槛 | Part权重 | BF dropout | 最优mAP轮次 | mAP / % | 配对Rank-1 / % |
|---|---:|---:|---:|---:|---:|---:|
| 优化版 q008 | 0.08 | 0.5 | 0.5 | 110 | 52.8468 | 67.7905 |
| 优化版 q004 | 0.04 | 0.5 | 0.5 | 110 | 52.5767 | 68.1492 |

记录位于 `reference/optimized_runs/`，指标文件采用0–1比例；两项指标来自同一检查点，不拼接跨轮次最高值。这些是单种子结果。

`reference/` 原有的 NightReID 52.5991 / 68.2927 和 Night600 12.3376 / 24.8165 等记录，来自加入局部优化之前的旧整理版；原 `VALIDATION.md` 也属于旧版本验证，不能当成当前新增模块的验证或性能结果。

## 训练

在仓库根目录运行，覆盖服务器路径。每次选择一个新的空输出目录：

```bash
python -u train.py --config_file configs/NightReID/vit_base_ics_mldc_cnl_neighbor.yml \
  DATASETS.ROOT_DIR ./data \
  MODEL.PRETRAIN_PATH ./pretrain_model/vit_base_ics_cfs_lup.pth \
  OUTPUT_DIR ./outputs/nightreid

python -u train.py --config_file configs/Night600/vit_base_ics_mldc_cnl_neighbor.yml \
  DATASETS.ROOT_DIR ./data \
  MODEL.PRETRAIN_PATH ./pretrain_model/vit_base_ics_cfs_lup.pth \
  OUTPUT_DIR ./outputs/night600
```

上述 NightReID 命令采用当前0.06/0.25/dropout0.3参数。复现表中的q008设置时，额外覆盖：

```text
NEIGHBOR.QUALITY_MARGIN 0.08 SOLVER.PART_WEIGHT 0.5 BATCHFORMER.DROPOUT 0.5
```

q004将上述全局门槛替换为0.04。`bash run.sh nightreid ...` / `bash run.sh night600 ...` 也可使用相同覆盖参数。

默认训练从SSL初始化，不提供断点续训。学习率采用实际代码公式：前20轮线性warmup，之后为 `0.002 + 0.998*(1+cos(pi*epoch/120))/2`。`SOLVER.WARMUP_EPOCHS` 与 `NEIGHBOR.WARMUP_EPOCHS` 分别控制学习率和邻域启用时间。

## 测试

```bash
python test.py --config_file configs/NightReID/vit_base_ics_mldc_cnl_neighbor.yml \
  DATASETS.ROOT_DIR ./data \
  TEST.WEIGHT ./outputs/nightreid/transformer_best.pth \
  OUTPUT_DIR ./outputs/nightreid
```

测试无需SSL初始化文件，只加载相匹配的优化模型检查点。由于新增PartFormer参数和像素统计buffer，旧整理版检查点不能直接通过当前 `strict=True` 加载。

## 日志及验证范围

训练记录包括实际配置、数据指纹、每轮损失与邻居覆盖、MLDC层权重及每10轮检索指标。最佳检查点按mAP选择。缓存只在成功优化步骤后更新，不随检查点保存；历史邻居教师没有同身份硬筛选。

发布时进行了Python语法、配置和入口检查，没有为上传重新启动完整训练。仓库不包含图片、预训练权重、实验检查点或运行缓存。

## 来源

- [TransReID-SSL](https://github.com/damo-cv/TransReID-SSL)：主干、预训练与工程基础。
- [NightReID](https://github.com/msm8976/NightReID)：数据集、检索协议和相关参考。
- [A3PFN](https://github.com/zhguoqing/A3PFN)：MLDC层级融合参考。
- [BatchFormer](https://github.com/zhihou7/BatchFormer)：跨样本Transformer参考，本项目使用缓存邻域适配。

原代码版权与许可证保留，见 `LICENSE` 和各源文件说明。
