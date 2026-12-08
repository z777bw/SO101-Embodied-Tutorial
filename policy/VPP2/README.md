# VPP2

本目录使用LIBERO，8 维本体状态和 7 维动作。视频专家来自 Wan2.1 I2V 14B，动作专家读取其多层特征。冻结视频主干可以复用观测对应的缓存。发布时把视频和动作专家分开保存，恢复动作模型需要同时读取视频训练第 10000 步与动作训练第 30000 步两个文件。

从 [VPP2.infer_action](vpp2/models/wan21_14b/vpp2.py) 看主计算，再读[视频特征和动作输入的构造](vpp2/libero/action_model.py)。参数取自[发布配置](../../config/VPP2/libero.json)。

## 权重与推理

本地目录应保留发布包中的 `checkpoints/libero/` 层级。外部 Wan 目录提供配置、Wan2.1 VAE、CLIP、T5 和 google/umt5-xxl tokenizer。动作和视频 DiT 从指定的两份发布权重加载。

以下代码用于具备足够内存的推理机器。weights/VPP2 表示固定版本权重的本地根目录。

```python
from policy.checkpoints import load_policy

model = load_policy("VPP2", "weights/VPP2", device="cuda", wan_dir="weights/Wan2.1-I2V-14B-480P")
```

在本机做低内存校验时运行 `policy/verify_cpu.sh VPP2`，所需 Python 环境见[复现说明](../../README.md#第二批模型与低内存验证)。抽查的真实参数为 `action_expert.action_encoder.bias`。完整模型权重和 SO101 真机轨迹尚未在这台机器上联测。

[固定版本源码](https://github.com/roboterax/video-prediction-policy-2/tree/a103a1e1784d3e45014549a82238894d3ed85959) · [发布权重](https://huggingface.co/Haodong082399/VPP2/tree/04824ddb3aae11f13db50984ed7d540c3b77dd9f) · [权重清单](release.json)
