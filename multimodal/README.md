# 国家一等奖方案：RGB / IR / Depth 双门控扩展

**🏆 国家一等奖方案 · RGB / IR / Depth 多模态目标检测**

这是“三源慧眼”**国家一等奖获奖项目**的多模态分支。以冻结的 **RGB epoch15** 为底座，与纯 RGB 59.09 分方案共享 RGB 权重；不是后来基于 epoch20 的实验。历史 Phase 3 记录为 **57.725**，不可与 Phase 2 的 59.09 跨阶段比较。

## 结构与训练

RGB ViT-L/Co-DINO 参数冻结，红外与深度各使用一个 ImageNet 初始化的 MobileNetV3-small。两路分别生成五层残差，与 RGB 特征融合。投影层零初始化，空间 sigmoid 门初值 0.1；先限制残差 RMS，再应用门控，IR/Depth 上限分别为 RGB 特征 RMS 的 0.01/0.005。它们是幅度上限，不是类别置信度或固定融合权重。

三模态共用 resize、crop、flip 几何变换。深度显式处理有效掩码和编码类型；无效深度不作为可靠残差。门控根据 RGB、辅助特征、有效区域与深度编码产生。独立 sigmoid 残差门控参考 SA-Gate 的设计方向，但不是 SA-Gate 原模型复现；参见源码的归因说明。

| 阶段 | 总 epoch | 训练分支 |
| --- | --- | --- |
| IR | 1–3 | 只启用 IR，Depth 关闭 |
| Depth | 4–6 | 只启用 Depth，IR 关闭 |
| Joint | 7–12 | 从各分支最佳 checkpoint 联合训练 |

单 GPU，batch=1、累积16；AdamW，适配器 LR=1e-4、编码器尾部 LR=1e-5，联合阶段均减半，WD=0.01、梯度裁剪0.1。独立阶段首轮冻结辅助编码器，随后微调第9层起的尾部；BN 统计保持冻结。联合阶段各模态 dropout=0.1。训练入口恢复完整480–1024尺度梯度，覆盖继承配置中的短实验尺度。RGB 参数始终不更新，但为训练辅助分支，检测头仍需向融合特征传播梯度。

历史训练完成12轮，选中 IR epoch3、Depth epoch4、Joint **总epoch7**，最终导出选中联合权重而非直接交付最后一轮。随机种子20261027。辅助训练1600张、每轮2623条重复采样；400张用于诊断选型。RGB 底座已训练过全部2000张，所以这400张 **不是独立留出验证集**，不以其 mAP 证明泛化提升。

## 源码来源与身份

五个核心模块 `gated_auxiliary.py`、`mobilenet_auxiliary.py`、`multimodal.py`、`train_gated.py`、`eval_attention.py` 在发布整理时与2026-11-11归档记录的源文件哈希一致。`source_provenance.json` 保留这些哈希，不包含服务器路径或样本清单。

- RGB epoch15 SHA-256：`32159247b74e4a5b808d8b7f249604af4d303257463db29d12b74c591d60e96c`
- 历史完整多模态模型 SHA-256：`d6f6249331f9e144ca22d523f7161ecd4242f2ad2d0e7abab871db9b41b7d709`
- 标签版本：`labels_clean_new_20260831`，聚合 SHA-256：`2557bd533011782d6a15efb4c0b7ff19d2071d594e59a6145c0d22bac4c03ea2`

发布修改限于路径适配、启动器、复用根目录工具以及删除对私有参考ZIP的依赖。新的Phase3导出入口要求显式指定阈值；代码使用 `score >= confidence`，不声称与历史未绑定文件哈希的线上包逐字节相同。`evaluate.py` 内旧的固定6338框入口是Phase2校准，不应用于Phase3。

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

启动器仅提供本仓库内部协作锁，不能替代服务器/队友的GPU调度；它不自动占用其它卡。代码发布不启动训练。旧GPU栈已移除，目前未重新验证全量训练或GPU推理；CPU结构检查不替代真实数值回归。数据、统计文件、模型和预测均不发布。
