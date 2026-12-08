# VFlash

VFlash 从图像和语言生成视觉规划结果，包括框、点、二维／三维轨迹和子任务文本。Eagle target 提供视觉语言上下文、词嵌入和 LM head；五层 drafter 一次预测一个视觉基元的多个位置。不同基元的接受规则由解码器实现。[模型内的 drafter](eaglevl/model/vflash/modeling_dflash.py) · [基元解码](eaglevl/model/vflash/generation.py)

上游已提供源码，target 与 drafter 的官方预训练权重仍待发布。若有自行训练的一对检查点，下面的入口会校对目标模型权重指纹、词表、层配置和基元定义。向 SO101 提供控制时还需把规划结果转换为对应坐标系中的轨迹和控制量。[NVIDIA 发布说明](https://github.com/NVlabs/Eagle/blob/main/Embodied/document/vflash/README.md) · [配对检查](eaglevl/model/vflash/binding.py)

```python
from policy.checkpoints import load_policy

planner = load_policy("VFlash", "weights/eagle-target", draft_dir="weights/vflash-draft", device="cuda")
```

在 Transformers 4.57.1 环境执行 `policy/verify_cpu.sh VFlash`。测试使用临时生成的轻量 Eagle 和五层 drafter，验证配对、序列化重载和固定输入上的前向输出。[小模型测试](test_checkpoint.py) · [上游版本](release.json)
