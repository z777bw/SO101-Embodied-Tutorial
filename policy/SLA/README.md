# SLA（Spatial Forcing）

本目录使用SLA_base，π0.5 骨干上的空间特征对齐。Pi0Align 继承动作采样器，在训练时提取指定层的视觉 token，经 AlignProjector 和空间教师特征计算余弦损失。发布树还包含 fc1、fc2 和 LayerNorm 的六个数组。Gemma 和图像编码器把多个层的参数沿层轴堆叠，因此 Orbax 的数组数和逐层 PyTorch 权重数不可直接比较。

从 [Pi0Align.compute_align_losses](openpi/models/pi0_align.py) 看主计算，再读[Pi0.sample_actions](openpi/models/pi0.py)。

## 权重与推理

加载器要求目录下有完整 params/ Orbax 树，返回 Flax NNX 模型。sample_actions 接收随机数 key 和具有图像、相机掩码、状态及 tokenized_prompt 的 Observation。数据归一化应使用与任务对应的统计量；SLA_base 发布包还提供 assets/SLA_base/norm_stats.json。

以下代码用于具备足够内存的推理机器。weights/SLA 表示固定版本权重的本地根目录。

```python
from policy.checkpoints import load_policy

model = load_policy("SLA", "weights/SLA", device="cpu")
```

在本机做低内存校验时运行 `policy/verify_cpu.sh SLA`，所需 Python 环境见[复现说明](../../README.md#第二批模型与低内存验证)。抽查的真实参数为 `action_out_proj.bias`。完整模型权重和 SO101 真机轨迹尚未在这台机器上联测。

[固定版本源码](https://github.com/OpenHelix-Team/Spatial-Forcing/tree/db09d6141f58b113261aaba840a835df5883c2cc) · [发布权重](https://huggingface.co/haofuly/SLA_base/tree/5bbdf3012ab643554aa2eb83ddeae9ace3dce476) · [权重清单](release.json)
