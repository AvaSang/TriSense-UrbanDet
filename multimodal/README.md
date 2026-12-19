# 国家一等奖方案：RGB / IR / Depth 双门控扩展

**🏆 国家一等奖方案 · RGB / IR / Depth 多模态目标检测**

这里介绍我们 **国家一等奖获奖项目“三源慧眼”** 的多模态方案。我们以冻结的 **RGB epoch15** 为底座，加入红外和深度辅助分支；RGB 权重与 Phase 2 取得 59.09 分的模型相同。这一版不是我们后来基于 epoch20 开展的实验。多模态方案在 Phase 3 的提交记录为 **57.725**，由于测试集不同，不与 Phase 2 分数横向比较。

## 结构与训练

我们在决赛答辩中以 **BRAID-DINO** 展示这套 RGB 主导的三模态方案：[答辩视频](../assets/defense/BRAID-DINO_120s.mp4) · [PDF 预览](../assets/defense/BRAID-DINO_defense.pdf) · [原版 PPT](../assets/defense/BRAID-DINO_defense.pptx)。

我们冻结 RGB ViT-L/Co-DINO 的参数，为红外与深度分别配置一个 ImageNet 初始化的 MobileNetV3-small。两路分别生成五层残差，与 RGB 特征融合。我们将投影层零初始化，空间 sigmoid 门初值设为 0.1；先限制残差 RMS，再应用门控，IR/Depth 上限分别为 RGB 特征 RMS 的 0.01/0.005。它们是幅度上限，不是类别置信度或固定融合权重。

三模态共用 resize、crop、flip 几何变换。深度显式处理有效掩码和编码类型；无效深度不作为可靠残差。门控根据 RGB、辅助特征、有效区域与深度编码产生。独立 sigmoid 残差门控参考 SA-Gate 的设计方向，但不是 SA-Gate 原模型复现；参见源码的归因说明。

| 阶段 | 总 epoch | 训练分支 |
| --- | --- | --- |
| IR | 1–3 | 只启用 IR，Depth 关闭 |
| Depth | 4–6 | 只启用 Depth，IR 关闭 |
| Joint | 7–12 | 从各分支最佳 checkpoint 联合训练 |

单 GPU，batch=1、累积16；AdamW，适配器 LR=1e-4、编码器尾部 LR=1e-5，联合阶段均减半，WD=0.01、梯度裁剪0.1。独立阶段首轮冻结辅助编码器，随后微调第9层起的尾部；BN 统计保持冻结。联合阶段各模态 dropout=0.1。训练入口恢复完整480–1024尺度梯度，覆盖继承配置中的短实验尺度。RGB 参数始终不更新，但为训练辅助分支，检测头仍需向融合特征传播梯度。

我们完成了12轮辅助训练，分别选中 IR epoch3、Depth epoch4，以及 Joint **总epoch7**，最终导出选中的联合权重，而非直接使用最后一轮。随机种子为20261027。辅助分支使用1600张图、每轮2623条重复采样，另外400张用于诊断选型。需要说明的是，RGB 底座已训练过全部2000张，所以这400张 **不是独立留出验证集**；我们不将其 mAP 作为泛化提升的证据。

## 源码来源与身份

为了便于核对，我们保留了比赛版本的源码哈希。五个核心模块 `gated_auxiliary.py`、`mobilenet_auxiliary.py`、`multimodal.py`、`train_gated.py`、`eval_attention.py` 与我们2026-11-11保存的归档记录一致。相关哈希写在 `source_provenance.json` 中，不包含服务器路径或样本清单。

- RGB epoch15 SHA-256：`32159247b74e4a5b808d8b7f249604af4d303257463db29d12b74c591d60e96c`
- 历史完整多模态模型 SHA-256：`d6f6249331f9e144ca22d523f7161ecd4242f2ad2d0e7abab871db9b41b7d709`
- 标签版本：`labels_clean_new_20260831`，聚合 SHA-256：`2557bd533011782d6a15efb4c0b7ff19d2071d594e59a6145c0d22bac4c03ea2`

这次开源整理中，我们主要适配了路径和启动器、复用了根目录工具，并移除了对私有参考ZIP的依赖。新的Phase3导出入口要求显式指定阈值，使用 `score >= confidence` 过滤。由于我们没有为对应的历史线上包保留完整的文件哈希关联，不能保证新导出包与它逐字节相同。`evaluate.py` 中保留的固定6338框入口用于Phase2校准，不应用于Phase3。

## 私有输入与运行

先按根目录文档安装同版 Co-DETR、应用 FP16 补丁并配置 CUDA 环境。以下路径均在 `multimodal/` 内，私有内容不随代码发布：

```text
datasets/train_2000/{visible,infrared,depth,labels_clean_new_20260831}/
datasets/splits/codino/{train.txt,val.txt,train_balanced_t300_r8.txt}
weights/rgb_epoch15/epoch_15.pth
weights/pretrained/mobilenet_v3_small-047dcff4.pth
```

三模态图片按同名 stem 匹配，RGB为三通道，IR/Depth的编码处理见加载器。提供历史有序划分和重复清单；缺少这些材料只能复现方法，不能承诺相同训练输入。MobileNet权重由torchvision官方模型来源取得，加载器核对其SHA256；只加载可信checkpoint。

从**仓库根目录**执行（示例GPU2，需自行确认空闲）：

```bash
python multimodal/run.py --gpu 2 prepare
python multimodal/run.py --gpu 2 train --output output/runs/gated_epoch15 --prepare-only
python multimodal/run.py --gpu 2 train --output output/runs/gated_epoch15 --resume --preflight-only
python multimodal/run.py --gpu 2 train --output output/runs/gated_epoch15 --resume
```

启动器工作目录为 `multimodal/`。`prepare` 会生成派生COCO与统计信息；只应在新派生目录运行。训练输出已存在时必须显式 `--resume`，并验证数据/代码/配置身份；该开源迁移版不能直接接管原服务器的训练状态。预检检查零初始化与RGB一致、辅助梯度、冻结RGB完整性和有限值。训练完成输出 `multimodal/weights/gated_epoch15/model.pth` 及 `inference_config.py`。

推理输入清单逐行填写测试RGB的**绝对路径**，对应IR/Depth应在同级模态目录。将清单放在忽略目录（如 `multimodal/datasets/test_images.txt`），不要提交到Git：

```bash
python multimodal/run.py --gpu 2 infer \
  --checkpoint weights/gated_epoch15/model.pth \
  --config weights/gated_epoch15/inference_config.py \
  --images datasets/test_images.txt --output output/phase3_gated \
  --confidence 0.30 --expected-images 1000
```

使用1536×960和2048×1280两尺度、WBF IoU0.75、mean-all、坐标置信度平方加权、每图最多100框，导出 `output/phase3_gated/submission.zip`。0.30仅为显式调用示例，不保证最优。推理拒绝覆盖已有输出。

我们提供的启动器只在本仓库内协调GPU使用，不能替代服务器或其他项目的调度，也不会自动占用其它卡。原GPU环境已清理，我们尚未在新环境中重跑全量训练和GPU推理；现有CPU检查不能替代这些验证。本次我们不发布数据、统计文件、模型权重和预测文件。
