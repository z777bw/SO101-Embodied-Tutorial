# VLA-JEPA

本目录使用DROID 预训练的 LeRobot 转换版，7 维动作。Qwen3-VL 对多视角图像和含动作占位符的指令编码。动作头读取 embodied action tokens，以流匹配生成动作块。训练时 V-JEPA 编码后续帧，动作条件预测器预测未来视觉特征。发布配置启用了世界模型，因此权重校验也覆盖了这条训练分支。

从 [VLAJEPAPolicy.predict_action_chunk](modeling_vla_jepa.py) 看主计算，再读[动作条件视频预测器](world_model.py)。参数取自[发布配置](../../config/VLAJEPA/config.json)。

## 权重与推理

处理器可传本地目录，也可以沿用发布配置中的 Hugging Face 模型名。权重校验直接从本仓库配置创建 Qwen 与 V-JEPA 骨干。原始预测器的 state_encoder、extrinsics_encoder 在发布权重中都有参数，是否使用外参由前向配置控制。

以下代码用于具备足够内存的推理机器。weights/VLAJEPA 表示固定版本权重的本地根目录。

```python
from policy.checkpoints import load_policy

model = load_policy("VLAJEPA", "weights/VLAJEPA", device="cuda", qwen_processor="weights/Qwen3-VL-2B-Instruct", video_processor="weights/vjepa2-vitl-fpc64-256")
```

在本机做低内存校验时运行 `policy/verify_cpu.sh VLAJEPA`，所需 Python 环境见[复现说明](../../README.md#第二批模型与低内存验证)。抽查的真实参数为 `model.action_model.action_decoder.layer1.bias`。完整模型权重和 SO101 真机轨迹尚未在这台机器上联测。

[固定版本源码](https://github.com/ginwind/VLA-JEPA/tree/ec907778b4af46a45742baf5ebfb2e055560346e) · [发布权重](https://huggingface.co/lerobot/VLA-JEPA-Pretrain/tree/e946c3e5b538d760f4b4ff239d1b1c12090c041d) · [权重清单](release.json)
