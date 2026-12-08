# LingBot-VLA

[上游源码](https://github.com/Robbyant/lingbot-vla/tree/4eb34b7693a0565c67433f8fac9c59a2e67eb60b) · [发布权重](https://huggingface.co/robbyant/lingbot-vla-4b/tree/87712223fb463f0f6a6565f8feba64c35418e393) · [版本与文件清单](release.json)

本次采用 4B 基础策略。[qwenvl_in_vla.py](qwenvl_in_vla.py) 定义 Qwen2.5-VL 视觉编码和语言主干，[modeling_lingbot_vla.py](modeling_lingbot_vla.py) 展开 Qwen 动作专家、分组注意力、前缀缓存和 Euler 流匹配采样。当前基础发布配置使用 eager 注意力。

```bash
# 在 so101 环境中建立隔离环境
python -m venv --system-site-packages ~/.venvs/so101-lingbot
source ~/.venvs/so101-lingbot/bin/activate
python -m pip install 'transformers==4.51.3'
python -m policy.LingBotVLA.test_parity
```

```python
model = load_policy("LingBotVLA", weights, device="cuda")
actions = model.predict_action_chunk(patches, camera_mask, token_ids, text_mask, state)
```

上游部署使用 Qwen/Qwen2.5-VL-3B-Instruct 的分词器和图像处理器。输入图像先按训练时的 Qwen 预处理缩放、归一化并切成方形网格，`patches[B,N,L,1176]` 中 1176 来自 `2×3×14×14`。另有相机掩码 `[B,N]`、语言 token 与掩码和已归一化的状态 `[B,75]`；浮点输入与模型同设备、同 bf16 精度。输出 `[B,50,75]` 需要按目标机器人的动作布局解包。测试用独立的 PyTorch SDPA 核对分组注意力，并在共享小型 eager 视觉和语言层的条件下，与上游的双专家前向、前缀/后缀编码和采样器比较最终动作，最大绝对误差为 0。

## 获取完整策略权重

需要完整加载时，在 `so101` 环境执行以下命令。仅做结构验证可直接跳到下一节。

```bash
hf download robbyant/lingbot-vla-4b --revision 87712223fb463f0f6a6565f8feba64c35418e393 --include 'model.safetensors' '*.json' --local-dir weights/LingBotVLA
```

## 检查权重

在仓库根目录运行。Python 示例使用的加载器是 `from policy.checkpoints import load_policy`，通用环境与验证方法见[项目首页](../../README.md)。

```bash
python -m policy.verify_checkpoint LingBotVLA --spot
python -m policy.LingBotVLA.test_parity /path/to/lingbot-vla
```
