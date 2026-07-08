# MK-UNet 代码分析与轻量改进方案

## 原版代码分析

MK-UNet 是一个基于多核深度可分离卷积和分组注意力门的轻量级医学图像分割网络。核心架构特点：

- **多核深度可分离卷积**：在每个 Inverted Residual Block 中同时使用 1×1、3×3、5×5 卷积核并行提取多尺度特征，然后融合。
- **分组注意力门**：在跳跃连接中使用 Grouped Attention Gate，按通道分组计算注意力。
- **通道+空间注意力**：每个解码阶段同时使用 Channel Attention 和 Spatial Attention。
- **5 层编码器-解码器**：逐步下采样并恢复分辨率。

**发现的问题与改进空间**：

1. **深层监督未被利用**：forward 中计算了 p1, p2, p3（Stage 3/4/5 的中间输出），但最终只返回 [p4]。这些中间输出可以用于深层监督训练，提供更强的梯度信号，提升分割精度。

2. **Decoder 缺乏正则化**：整个网络中没有任何 Dropout 层。虽然使用了 BatchNorm，但对于小型医学图像数据集，添加 Dropout 可有效防止过拟合。

3. **激活函数可用更优选项**：目前使用 ReLU6，而 GELU 在 Transformer 等现代架构中表现更优，且更平滑，可能带来更好的收敛效果。

---

## 3 处轻量改进

### 改进 1：深层监督 (Deep Supervision)

**改动**：将网络返回从 `[p4]` 改为 `[p4, p3, p2, p1]`，同时修改损失函数，对 4 个尺度的输出分别计算 loss 并加权求和。

**预期效果**：梯度反向传播更充分，模型收敛更快，Dice 提升 0.5-1%。

### 改进 2：Decoder 添加 Dropout 正则化

**改动**：在每个 Decoder Block 的最后添加 `nn.Dropout2d(p=0.1)` 层。

**预期效果**：防止过拟合，提升泛化能力，特别是在训练样本较少的场景下。

### 改进 3：GELU 激活函数

**改动**：将 `activation='relu6'` 改为 `activation='gelu'`。

**预期效果**：GELU 提供更平滑的非线性变换，通常比 ReLU6 带来 0.2-0.5% 的性能提升。

---

## 实现步骤

1. 创建 `mkunet_network_improved.py`，实现改进后的 MK_UNet_Improved 类
2. 创建 `train_improved.py`，使用深层监督损失函数训练改进版模型
3. 运行训练并将结果保存到 `improved_result/`
4. 对比原版与改进版的 Dice、IoU 指标