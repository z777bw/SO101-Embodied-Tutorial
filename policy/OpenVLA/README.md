# OpenVLA

[上游源码](https://github.com/openvla/openvla/tree/c8f03f48af692657d3060c19588038c7220e9af9) · [发布权重](https://huggingface.co/openvla/openvla-7b/tree/47a0ec7fc4ec123775a391911046cf33cf9ed83f) · [版本与文件清单](release.json)

[processing_prismatic.py](processing_prismatic.py) 为同一张 RGB 图做 DINOv2 和 SigLIP 两种预处理。[modeling_prismatic.py](modeling_prismatic.py) 拼接两塔的 patch 特征，经投影后插入 Llama 的文本序列。语言模型依次生成动作 token，最后用选定数据集的分位数恢复控制量。读 `predict_action` 可看到 token 编号如何映射到动作区间。

在已激活的 so101 中建立独立环境，保留现有 PyTorch。下列示例中的 `weights` 是完整发布目录，包含三份权重、视觉预处理配置和 tokenizer。

```bash
python -m venv --system-site-packages ~/.venvs/so101-openvla
source ~/.venvs/so101-openvla/bin/activate
python -m pip install 'transformers==4.40.1' 'tokenizers==0.19.1' 'timm==0.9.10'
```

```python
from transformers import AutoTokenizer
from policy.OpenVLA.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

model = load_policy("OpenVLA", weights, device="cuda")
processor = PrismaticProcessor(PrismaticImageProcessor.from_pretrained(weights), AutoTokenizer.from_pretrained(weights))
batch = processor("In: What action should the robot take to pick up the cube?\nOut:", rgb_image).to("cuda")
action = model.predict_action(**batch, unnorm_key="bridge_orig", do_sample=False)
```

`bridge_orig` 的单步动作使用末端平移、旋转和夹爪共 7 维。做 SO101 数据集适配时要选定末端控制或关节控制协议，并训练相应动作编码、保存分位数。仅修改 `unnorm_key` 不能把末端位姿变成关节目标。小模型对照涵盖视觉前缀、语言 logits 和最终动作解码。

## 获取完整策略权重

需要完整加载时，在 `so101` 环境执行以下命令。仅做结构验证可直接跳到下一节。

```bash
hf download openvla/openvla-7b --revision 47a0ec7fc4ec123775a391911046cf33cf9ed83f --include 'model-*.safetensors' '*.json' '*.model' --local-dir weights/OpenVLA
```

## 检查权重

在仓库根目录运行。Python 示例使用的加载器是 `from policy.checkpoints import load_policy`，通用环境与验证方法见[项目首页](../../README.md)。

```bash
python -m policy.verify_checkpoint OpenVLA --spot
python -m policy.test_source_parity OpenVLA /path/to/upstream-checkout
```
