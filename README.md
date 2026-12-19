# 三源慧眼——面向城市场景的多模态目标检测

**🏆 国家一等奖方案 · National First Prize Award-Winning Solution**

**TriSense-UrbanDet** · [GitHub](https://github.com/AvaSang/TriSense-UrbanDet) · [Apache-2.0](LICENSE)

本项目是团队最终获得 **国家一等奖的获奖方案**——“三源慧眼：面向城市场景的多模态目标检测”的开源仓库，包含 RGB 主基线及 [RGB/IR/Depth 双门控多模态扩展](multimodal/README.md)。

| 方案（Phase 2） | 用户回报的线上分数 |
| --- | ---: |
| grouped 1600 张，epoch16，单尺度 | 58.155 |
| 同一权重，两尺度 | 58.476 |
| 清洗标签全量 2000 张，epoch13，两尺度 | 58.906 |
| 清洗标签全量 2000 张，epoch15，两尺度 | **59.09** |

团队最终获得国家一等奖（获奖事实由团队确认）。59.09 对应纯 RGB 模型的历史 Phase 2 成绩；多模态扩展的历史 Phase 3 记录为 57.725，两者不能跨阶段横向比较，也不是此次开源重新测得的分数。当前版本完成代码整理及 CPU 检查；旧训练环境已清理，尚未重新完成 GPU 训练/推理验证。

原创代码采用 [Apache License 2.0](LICENSE)。Co-DETR 衍生配置及补丁保留上游 MIT 许可，见 [第三方声明](NOTICE)；代码许可不涵盖比赛数据和预训练/最终模型的再分发授权。

## 方法

- Co-DINO ViT-L，24 层、1024 维，1500 queries、五尺度特征。
- 公开 COCO 权重的分类头映射到 12 类，随后从该初始化全量重训；不是从 grouped epoch16 续训。
- 全量 2000 张、15180 个框；整图长尾重复采样，每轮 3268 条、28125 次框曝光。
- 4 GPU × 每卡 1 图 × 累积 4 次，有效 batch 16；AdamW LR `5e-5`、WD `0.01`，layer decay `0.8`。
- 先训练 13 epoch，warmup 250 iter，epoch10/11 衰减；恢复 epoch13 的优化器与进度继续到 epoch15，不重启学习率。
- 同一 epoch15 权重在 `1536×960`、`2048×1280` 推理，保持比例，无翻转。WBF IoU `0.75`、等权、`mean-all`、坐标权重为置信度平方，每图最多 100 框。
- Phase 2 从全部 1000 张候选中全局保留 **6338 框**。这不是对新模型设置 conf=0.50；0.50 是历史参考模型用于确定框数的阈值。

12 类顺序：`person, boat, animal, seat, sign, bicycle, car, ball, light, garbage_can, uav, tricycle`。

## 目录

```text
codetr_configs/             原始训练配置的可迁移版本
configs/tta.json            固定两尺度及 WBF 配方
patches/                   Co-DETR 历史 FP16 修复
codetr_compat/              MMCV 版本兼容层
scripts/train.sh            13 epoch + 显式恢复到 15 epoch
tools/prepare_data.py       私有标签/历史清单转换
infer_codetr_multiscale.py  两尺度推理与融合
export_submission.py       固定预算或置信度导出
test_*.py                  CPU 单元测试
docs/                      环境、产物来源、发布边界
```

不附带比赛图片、标签、带图片名的训练清单、权重、提交包或完整实验日志。它们的发布许可不能由代码许可替代。数据与最终权重须由具有合法访问权限的复现者自行准备；本仓库不宣称从零下载即完整复现。

## 1. 环境与第三方代码

参见 [环境说明](docs/ENVIRONMENT.md)。在新环境安装，勿修改共享训练环境：

```bash
git clone https://github.com/Sense-X/Co-DETR.git third_party/Co-DETR
git -C third_party/Co-DETR checkout 26653521e47157fdd819e764b4bb949057ea9f3b
git -C third_party/Co-DETR apply --check ../../patches/codetr-fp16.patch
git -C third_party/Co-DETR apply ../../patches/codetr-fp16.patch
```

Co-DETR 的 MIT 许可及声明保留于 [licenses/Co-DETR-MIT.txt](licenses/Co-DETR-MIT.txt)。这里只附必要差异补丁，不把整个第三方仓库纳入版本控制。

## 2. 私有数据与初始化

将合法取得的 RGB 图像、清洗标签、历史有序平衡清单分别放到 `data/visible/`、`data/labels_clean/`、`data/train_balanced_t375_r8.txt`。脚本保留清单顺序与重复次数，将旧清单中的路径按文件名映射到新图片目录：

```bash
python tools/prepare_data.py --images data/visible --labels data/labels_clean \
  --balanced-manifest data/train_balanced_t375_r8.txt --output data/annotations
```

历史重复清单由原标签按类别图片频次生成，target=375、max-repeat=8、seed=20261005；之后用清洗标签转换框。**不能用清洗标签重新生成重复清单后声称完全相同。** 通用重采样算法保留在 `prepare_balanced_yolo.py`，新数据可用，但不保证 3268 条。缺少原清单/对应标签时只能复现方法，不是历史训练输入。

从 Co-DETR 官方模型说明获取 `co_dino_5scale_vit_large_coco.pth`，放入 `weight/codetr/`，核对 [产物哈希](docs/ARTIFACTS.md) 后适配：

```bash
python make_codetr_vitl_aic_init.py
```

只加载可信来源的 PyTorch 检查点。适配脚本依赖 `make_codetr_swinl_aic_init.py` 中的公共类别映射；保留该文件不表示最终方案使用 Swin-L。

## 3. 训练

从仓库根目录执行；确认所选四张卡可用。以下命令会真正启动训练：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh 13 runs/reproduce
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh 15 runs/reproduce
```

第二步显式恢复 `runs/reproduce/epoch_13.pth`，而非只加载模型参数。若已开始续训，脚本拒绝重跑；中断恢复需核对最新完整 checkpoint 后另行显式恢复。全量阶段 `--no-validate`，没有独立验证集；配置继承链保留的验证字段不意味着使用训练内指标挑 epoch。epoch15 只是历史已提交候选中较好的一份，不保证普遍最优。非确定性训练不承诺权重逐字节一致。

## 4. 推理与提交

准备 Phase 2 的 RGB 测试图片目录 `data/phase2/visible/`；使用新输出路径，脚本拒绝覆盖已有两尺度预测：

```bash
python infer_codetr_multiscale.py \
  --weights runs/reproduce/epoch_15.pth \
  --config codetr_configs/co_dino_vitl_coco_aic_clean_allrefit_e15_extension.py \
  --plan configs/tta.json --source data/phase2/visible \
  --output outputs/epoch15_tta --device cuda:0
python export_submission.py --input outputs/epoch15_tta_sanitized.zip \
  --output outputs/submission_6338 --budget 6338
```

生成 `outputs/submission_6338.zip` 和审计 JSON；默认要求 1000 个 TXT，空图保留。固定预算直接使用已知 6338，不需要分发早期 YOLO 提交包。排序、平分处理和 TXT 输出沿用历史代码。

其他测试集可使用显式阈值，例如 `--confidence 0.30`（替换 `--budget 6338`）；非 1000 张须指定 `--expected-images N`。Phase 2 的固定预算与阈值都不应被当成跨数据集最优参数。`configs/tta.json` 中 grouped 权重哈希记录的是配方选择来源，部署 epoch15 不应启用 `--require-planned-weights`。

## 5. 验证与发布

```bash
pip install -r requirements-test.txt
python -m pytest -q
python tools/audit_release.py
```

CPU 测试覆盖 WBF、全局预算、导出、确定性 ZIP 及多模态归档身份，不替代 GPU 端到端验证。本次 26 项测试通过；历史 RGB 预测经新导出入口生成的提交与 59.09 归档 ZIP 哈希完全一致，见 [验证记录](docs/VALIDATION.md)。发布前逐项检查 [发布清单](docs/RELEASE_CHECKLIST.md)。
