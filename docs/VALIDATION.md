# 发布候选验证记录

日期：2026-12-19。

- CPU 测试：22 passed。独立临时环境使用 Python 3.11、NumPy 1.26.4、pytest 8.4.2；GPU 历史环境是 Python 3.10，二者不混称。
- 23 个 Python 文件通过 AST 语法检查；训练 shell 通过 `bash -n`。
- 源码卫生检查通过：不包含服务器 home 路径、检查器覆盖的常见 token/private-key 格式、模型或图片；该检查不是完备的凭据扫描证明。
- FP16 补丁对历史第三方工作树通过 `git apply --reverse --check`，验证其对应当前保留差异；未修改第三方工作树。
- 用历史 epoch15 两尺度融合原始候选调用新的 `export_submission.py --budget 6338`，与 59.09 归档比较：1000 个 TXT 逐字节一致、6338 框，且确定性 ZIP 的 SHA-256 也相同：`ac6c3cebeb647e58e5ccecfd1aedaadb034f83a049c06fed8cf4da6bccbc0b4c`。

历史预测和原提交仅在本地用于回归，没有复制到发布目录。没有重新训练、没有跑 GPU 推理、没有重新查询线上成绩。README 中的 GitHub CI 是待上传后运行的配置，不能将本地测试通过写成 GitHub CI 已通过。

## 多模态发布增量

- 团队确认最终获得国家一等奖；README 已改为明确的获奖事实陈述。
- CPU 测试扩展至26项并全部通过，新增核心源码哈希、12轮阶段安排、配置继承完整性和RGB epoch15路径身份检查。
- 五个核心模块与历史训练计划所记源码SHA256一致；复用的COCO转换/标签解析函数与历史辅助工具AST一致。
- 使用本地可信官方MobileNet权重，在CPU、PyTorch2.5.1/torchvision0.20.1下验证IR及Depth的零初始化、投影梯度、冻结编码器、RMS上限，以及全无效深度零残差。该环境不是历史CUDA训练环境，不声称GPU端到端复现已完成。
- 提供可重跑的 `multimodal/check_auxiliary_cpu.py --checkpoint PATH`；权重和私人路径不进入仓库。
