# PrismWAM

本目录使用LIBERO，两个相机，16 步动作块。RGB 和深度专家有各自的输入输出层，中间共享一组 Wan Transformer 块。深度查询读取 RGB 的历史，动作查询可以读取深度。沿着 infer_action 可以看到两路视觉输入、历史帧、机器人状态和文本条件如何进入去噪器。

从 [PrismWAMRGBDepthAction.infer_action](prismwam/models/wan22/rgb_depth_action.py) 看主计算，再读[历史帧、统计量与动作解码](prismwam/deployment/policy.py)。参数取自[发布配置](../../config/PrismWAM/config.yaml)。

## 权重与推理

发布根目录下保留 libero/policy.pt、libero/rgb_vae.safetensors、libero/depth_vae.pt、配置和统计量。模型级入口接受缓存的 context 和 context_mask。需要直接处理指令时，可使用 deployment/policy.py 的 load_policy，它按导出配置准备 T5 和分词器。LIBERO 发布动作是末端增量和夹爪。

以下代码用于具备足够内存的推理机器。weights/PrismWAM 表示固定版本权重的本地根目录。

```python
from policy.checkpoints import load_policy

model = load_policy("PrismWAM", "weights/PrismWAM", device="cuda")
```

在本机做低内存校验时运行 `policy/verify_cpu.sh PrismWAM`，所需 Python 环境见[复现说明](../../README.md#第二批模型与低内存验证)。抽查的真实参数为 `mot.mixtures.action.action_encoder.bias`。完整模型权重和 SO101 真机轨迹尚未在这台机器上联测。

[固定版本源码](https://github.com/THUSI-Lab/PrismWAM/tree/e391e0dcc71d97e891ca451edd7d78a0fd58be1a) · [发布权重](https://huggingface.co/THUSI-Lab/PrismWAM/tree/da65309b70cafa1149840bea0030a574dbf5265f) · [权重清单](release.json)
