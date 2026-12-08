# Motus

本目录使用RoboTwin 2，14 维双臂状态与动作。从首帧、机器人状态、Qwen 图文输入和预编码的 T5 语言特征开始。理解专家把 VLM 的隐藏状态投影到视频／动作模型使用的空间。联合注意力让视频 token 和动作 token 交换信息，采样器同时产生未来画面与动作块。时间步、空间网格、动作频率比和权重共享都影响这一计算。

从 [Motus.inference_step](models/motus.py) 看主计算，再读[动作专家](models/action_expert.py)。参数取自[发布配置](../../config/Motus/config.json)。

## 权重与推理

完整计算需要外部 Wan2.2 VAE、Qwen3-VL 处理器和与输入指令对应的 T5 特征。发布文件来自 DeepSpeed，权重在 `module` 中。参数名包含多个模块对同一组权重的引用。

以下代码用于具备足够内存的推理机器。weights/Motus 表示固定版本权重的本地根目录。

```python
from policy.checkpoints import load_policy

model = load_policy("Motus", "weights/Motus", device="cuda", vae_path="weights/Wan2.2-TI2V-5B/Wan2.2_VAE.pth")
```

在本机做低内存校验时运行 `policy/verify_cpu.sh Motus`，所需 Python 环境见[复现说明](../../README.md#第二批模型与低内存验证)。抽查的真实参数为 `action_expert.blocks.0.ffn.0.bias`。完整模型权重和 SO101 真机轨迹尚未在这台机器上联测。

[固定版本源码](https://github.com/thu-ml/Motus/tree/88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf) · [发布权重](https://huggingface.co/motus-robotics/Motus_robotwin2/tree/ab74bc214f7fc5952c85198e062c5f8bf1dc47a7) · [权重清单](release.json)
