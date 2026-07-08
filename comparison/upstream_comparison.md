# 本地课程项目与官方 MK-UNet 仓库差异说明

## 1. 比对基线

- 官方仓库: `https://github.com/SLDGroup/MK-UNet`
- 本地 git 远端: `origin -> https://github.com/SLDGroup/MK-UNet.git`
- 已验证本地仓库提交 `HEAD = origin/main = 2fa8b23`

这说明当前仓库本体就是官方 MK-UNet 仓库；课程项目的主要工作体现在工作区新增文件、改写文档和少量对官方工具函数的修补上。

## 2. 与官方一致的核心代码

以下官方核心文件当前与上游提交一致:

- `mkunet_network.py`
- `requirements.txt`
- `utils/dataloader_polyp.py`
- `LICENSE`
- `mkunet_architecture.png`

## 3. 相对官方发生修改的文件

### 3.1 直接修改官方已有文件

- `README.md`
  - 已从官方项目说明改写为课程项目说明
  - 早期版本把论文标题和会议名写错
- `utils/utils.py`
  - 对 `cal_params_flops()` 做了 1 处兼容性修补
  - 从官方的硬编码 `.cuda()` 改为自动跟随模型设备:

```python
device = next(model.parameters()).device
input = torch.randn(1, 3, size, size).to(device)
```

这项修改是合理的，能避免在 CPU 环境下直接报错。

### 3.2 本地新增、官方不存在的文件

- `train_original.py`
  - 基于官方 `train_polyp.py` 改写
  - 更偏向本地 CPU 友好训练和结果落盘
- `train_original_acdc.py`
  - ACDC 四分类训练脚本
  - 官方仓库没有这条训练链路
- `mkunet_network_improved.py`
  - 本地改进版网络
  - 引入 Deep Supervision、GELU、Dropout
- `comparison/*`
  - 本地实验分析文档与图表
- `results_original/*`
  - 本地原版实验结果
- `results_improved/*`
  - 本地改进版实验结果
- `MK_UNet_Release/*`
  - 课程项目发布副本
- `dataset_acdc/*`
  - 本地使用的数据集
- `pyenv/*`
  - 本地 Python 环境，不属于官方仓库源码

## 4. 结论

- 你的项目不是“另外下载了一份不明来源代码”，而是直接在官方 MK-UNet 仓库基础上继续做课程复现与改进。
- 论文相关的主要错误不在核心模型代码，而在课程项目文档元信息:
  - 会议被写成了 `CVPR 2025`
  - 标题被写成了包含 `Grouped Attention Gate` 的非官方版本
- 核心可复用判断:
  - 官方原版代码基线可信
  - 你的 ACDC 训练脚本、改进版模型和实验分析属于本地扩展
  - `utils/utils.py` 中关于设备的修补值得保留
