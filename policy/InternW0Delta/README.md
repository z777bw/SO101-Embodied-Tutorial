# InternW0-Δ

本目录使用RoboDojo，双臂动作映射到 80 维统一空间。视频专家追加用于预测未来变化的查询，动作专家同时接收冻结 RynnBrain 的语义特征与机器人状态。在线推理入口会准备相机观测、本体状态、动作有效维和历史条件，再逐步去噪。RoboDojo 配置把三相机图像组合到一幅画面中。

从 [infer_online_action_chunk](wam/inference/online_action_policy.py) 看主计算，再读[未来查询与 VLM 条件的初始化](wam/model/world_action_model.py)。参数取自[发布配置](../../config/InternW0Delta/config.yaml)。

## 权重与推理

robodojo.pt 包含 MoT 和两组本体投影；冻结 VLM 的 adapter 状态为空。完整推理另需 Wan2.2 VAE、RynnBrain 权重与处理器，以及按发布配置使用的文本特征。本次核对了动作分支的 2048 维 RynnBrain 接口，冻结 VLM 的本地权重加载尚未实测。

以下代码用于具备足够内存的推理机器。weights/InternW0Delta 表示固定版本权重的本地根目录。

```python
from policy.checkpoints import load_policy

model = load_policy("InternW0Delta", "weights/InternW0Delta", device="cuda", vlm_dir="weights/RynnBrain1.1-2B")
```

在本机做低内存校验时运行 `policy/verify_cpu.sh InternW0Delta`，所需 Python 环境见[复现说明](../../README.md#第二批模型与低内存验证)。抽查的真实参数为 `action_proprio_encoder.bias`。完整模型权重和 SO101 真机轨迹尚未在这台机器上联测。

[固定版本源码](https://github.com/InternRobotics/InternW0-Delta/tree/90801baa3bdc7829c1e4989edfe3d0fb2410ea6a) · [发布权重](https://huggingface.co/InternRobotics/InternW0-Delta-RoboDojo/tree/4e705865a063ecc47a614c8810a3b2c65f16accb) · [权重清单](release.json)
