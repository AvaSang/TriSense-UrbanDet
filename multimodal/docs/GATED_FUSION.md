# 门控归因与实现边界

历史源码记录的设计参考是 Chen et al., ECCV 2020, SA-Gate（arXiv:2007.09183）。本项目实现独立的 RGB 条件 sigmoid 残差门，不是对该论文模型或结果的复现。

项目特定部分包括：IR/Depth 独立分支、零初始化投影、深度有效区域与编码提示、在门控前施加 RGB 相对 RMS 上限、冻结 RGB 参数，以及独立阶段加联合阶段训练。详细运行方式见 [多模态说明](../README.md)。相关检测器与预处理适配基于 Co-DETR/MMDetection，许可边界见根目录 NOTICE。
