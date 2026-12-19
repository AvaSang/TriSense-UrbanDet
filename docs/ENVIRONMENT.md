# 环境复建

历史核心版本：Python 3.10、PyTorch 2.0.1+cu118、torchvision 0.15.2+cu118、mmcv-full 1.7.2、Co-DETR 内置 MMDetection 2.x（环境中报告 mmdet 2.28.2）、NumPy 1.26.4。Co-DETR 固定提交 `26653521e47157fdd819e764b4bb949057ea9f3b`。

下面是复建起点，不是已在当前机器验证成功的安装锁文件。CUDA 扩展需适配驱动、Python 与 PyTorch ABI；如历史 wheel 不可获取，须按相同版本源码编译。

```bash
conda create -n aic2026-release python=3.10 -y
conda activate aic2026-release
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
pip install -r requirements-runtime.txt
pip install -r third_party/Co-DETR/requirements/runtime.txt
```

不要另装新版 mmdet/MMCV 2.x 替代旧框架。训练入口把第三方源码放入 PYTHONPATH；推理入口显式加入源码路径。MMCV 1.7.2 兼容层仅绕过旧源码的版本上限检查，不解决 CUDA ABI 问题。

训练前必须应用 `patches/codetr-fp16.patch`：修正混合精度下检测头目标分配与 loss 张量的 dtype。该补丁从历史工作树保留，不修改原工作树。仅版本号相同但没有该补丁，不视作同一训练环境。

原始环境导出含服务器目录和无关包，因此不直接发布整个 conda dump。`requirements-runtime.txt` 只保留核心依赖，非完全锁定环境。当前发布不能承诺一键安装或 GPU 数值逐位一致。
