# Xiaomi Robotics-0

本目录使用LIBERO，Qwen3-VL + 动作 DiT。视觉语言骨干先处理多相机图像和文本，将语言各层的 K/V 留在缓存。动作 DiT 对带噪动作、状态和时间步编码，关注缓存与当前动作序列，通过多步积分输出动作。模型的 32 维输入输出有动作掩码，处理器按机器人类型解码有效维。

从 [MiBoTForActionGeneration.forward](modeling_mibot.py) 看主计算，再读[MiBotProcessor.get_action_mask 与 decode_action](processing_mibot.py)。参数取自[发布配置](../../config/XiaomiR0/config.json)。

## 权重与推理

把两个 safetensors 分片放在同一发布根目录。完整推理时用 MiBotProcessor.from_pretrained 读取该发布包的 tokenizer、图像配置和动作统计。传入 base 与 wrist 图像、state、action_mask 和整数 seed，读取返回值的 actions，然后调用 decode_action。

以下代码用于具备足够内存的推理机器。weights/XiaomiR0 表示固定版本权重的本地根目录。

```python
from policy.checkpoints import load_policy

model = load_policy("XiaomiR0", "weights/XiaomiR0", device="cuda")
```

在本机做低内存校验时运行 `policy/verify_cpu.sh XiaomiR0`，所需 Python 环境见[复现说明](../../README.md#第二批模型与低内存验证)。抽查的真实参数为 `dit.layers.0.attn.qkv_proj.bias`。完整模型权重和 SO101 真机轨迹尚未在这台机器上联测。

[固定版本源码](https://github.com/XiaomiRobotics/Xiaomi-Robotics-0/tree/7c316604d43357d10b06d11fae4c39290c447da5) · [发布权重](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-0-LIBERO/tree/fc04bbdcc53e498695cfad95d1199091396ef55b) · [权重清单](release.json)

小模型计算测试使用图像 patch、文本 token 和状态输入，对照两分片重载前后的动作采样。使用 Transformers 4.57.1 环境执行 `python -m policy.XiaomiR0.test_checkpoint`。
