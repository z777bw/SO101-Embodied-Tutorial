# AW-0

本目录使用AgenticWAM 混合数据预训练，64 维统一状态和动作。视频专家使用 Cosmos DiT，动作专家和代码专家分别处理机器人控制与计划 token。GenericMoT 把三个专家的 Q/K/V 合并做注意力，再由各专家处理自身的输出。infer_action_trimodal 接收多相机观测、本体状态和文本嵌入，联合采样。

从 [AgenticWAMCosmos.infer_action_trimodal](agenticwam/models/cosmos_mot/agenticwam_model.py) 看主计算，再读[三个专家的联合注意力](agenticwam/models/cosmos_mot/generic_mot.py)。参数取自[发布配置](../../config/AW0/config.yaml)。

## 权重与推理

发布文件包含 dit、本体状态投影和 Qwen 视觉 merger。冻结的视觉塔和 VAE 来自基础资产，SDAR 目录还提供 tokenizer，文本条件使用 Cosmos-Reason1 的预计算嵌入。读代码时可在 _trainable_state_dict 中看到参数归属。

以下代码用于具备足够内存的推理机器。weights/AW0 表示固定版本权重的本地根目录。

```python
from policy.checkpoints import load_policy

model = load_policy("AW0", "weights/AW0", device="cuda", vae_path="weights/Wan2.2_VAE.pth", sdar_dir="weights/SDAR-1.7B", qwen_dir="weights/Qwen3-VL-2B-Instruct")
```

在本机做低内存校验时运行 `policy/verify_cpu.sh AW0`，所需 Python 环境见[复现说明](../../README.md#第二批模型与低内存验证)。抽查的真实参数为 `code_vision.vit.merger.linear_fc1.bias`。完整模型权重和 SO101 真机轨迹尚未在这台机器上联测。

[固定版本源码](https://github.com/ZhuoyangLiu2005/agentic-wam/tree/275818e5787d59012eba4c43504342f1201ad25b) · [发布权重](https://huggingface.co/miniFranka/agentic-wam-pretrain-yamego3k-soup-e1/tree/8ed8443b35521455286c4524280da107f601b269) · [权重清单](release.json)
