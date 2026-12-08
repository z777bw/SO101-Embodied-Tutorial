# OpenWAM-α

本目录使用Sim-LIBERO，step 10690。从 dual_system / joint_self_attn 配置可以追踪 Wan 视频主干和独立动作 DiT 的构建。多层混合注意力把视觉与动作 token 联系起来，本体状态进入文本条件空间。动作骨干使用 80 维统一表示，部署层负责恢复具体机器人的动作维度和统计量。

从 [DualSystemSelfAttnArchitecture.forward](openwam/model/architectures/dual_system/joint_self_attn.py) 看主计算，再读[联合去噪引擎](openwam/deploy/engine.py)。参数取自[发布配置](../../config/OpenWAMAlpha/config.yaml)。

## 权重与推理

发布 safetensors 包含视频 DiT、VAE、文本编码器、动作骨干和本体投影。保留发布包的 tokenizer/google/umt5-xxl 和归一化资产。模型级 forward 返回去噪预测，完整动作块由 JointInferenceEngine 计算，WAMPolicy.predict_action 再按执行步长取动作。

以下代码用于具备足够内存的推理机器。weights/OpenWAMAlpha 表示固定版本权重的本地根目录。

```python
from policy.checkpoints import load_policy

model = load_policy("OpenWAMAlpha", "weights/OpenWAMAlpha", device="cuda")
```

在本机做低内存校验时运行 `policy/verify_cpu.sh OpenWAMAlpha`，所需 Python 环境见[复现说明](../../README.md#第二批模型与低内存验证)。抽查的真实参数为 `action_backbone.action_decoder.bias`。完整模型权重和 SO101 真机轨迹尚未在这台机器上联测。

[固定版本源码](https://github.com/OpenWAM-Official/OpenWAM/tree/66b047b9e2ef03c0fe5e9b30fe63c04c31b5a574) · [发布权重](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-LIBERO/tree/110b07e4d5581c81520a77419cbb0e9371df231b) · [权重清单](release.json)
