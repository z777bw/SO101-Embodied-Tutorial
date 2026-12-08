# DiT4DiT

[上游源码](https://github.com/Mondo-Robotics/DiT4DiT/tree/66a6f3a12e2c8740157c1e478795952c040d31dd) · [发布权重](https://huggingface.co/mondo-robotics/dit4dit-model/tree/46237aebd3df427fcfb6a8ddc5ba5a3ab7b04a44) · [版本与文件清单](release.json)

[cosmos25.py](cosmos25.py) 从 Cosmos-Predict2.5 的视频生成过程中提取隐状态，LIBERO 配置指定 transformer 的第 17 号 block。[ActionDiT.py](ActionDiT.py) 以这些视觉语言特征和本体状态为条件，对动作块做流匹配。[modeling_dit4dit.py](modeling_dit4dit.py) 串起准备相机图像、提取特征和采样动作的完整路径。

将包含 `dit4dit_libero/final_model/pytorch_model.pt` 的根目录传给加载器。将 Cosmos-Predict2.5-2B 的 Diffusers 配置目录传给 `cosmos_path`，其中需要 `text_encoder/config.json`、`transformer/config.json`、`vae/config.json`、`scheduler/scheduler_config.json` 和完整 `tokenizer/`。代码逐个构造这三张网络，从 DiT4DiT 的主 checkpoint 加载全部参数，无需重复下载 Cosmos 基础权重。只做形状校验时，仓库内配置就足够。

```python
model = load_policy("DiT4DiT", weights, cosmos_path=cosmos_dir, device="cuda")
result = model.predict_action([{"image": [camera_image], "lang": instruction, "state": state}])
actions = result["normalized_actions"]
```

`camera_image` 是 PIL RGB 图像，`state` 为单样本归一化的 `[1,16]`。输出 `[B,8,8]` 中含 LIBERO 内部动作槽，适配 SO101 需明确有效维、关节或末端控制语义、相机视角和反归一化。数值对照固定了 Cosmos 输出特征，与官方比较小型动作专家的完整采样。另用小型 Qwen、Wan VAE 和 Cosmos 实现完整 CUDA 路径，保存并严格重载权重后，从同一 RGB、指令和状态得到相同的 8 × 8 个动作值。

## 获取完整策略权重

需要完整加载时，在 `so101` 环境执行以下命令。仅做结构验证可直接跳到下一节。

```bash
hf download mondo-robotics/dit4dit-model --revision 46237aebd3df427fcfb6a8ddc5ba5a3ab7b04a44 --include dit4dit_libero/final_model/pytorch_model.pt --local-dir weights/DiT4DiT
```

## 检查权重

在仓库根目录运行。Python 示例使用的加载器是 `from policy.checkpoints import load_policy`，通用环境与验证方法见[项目首页](../../README.md)。

```bash
python -m policy.verify_checkpoint DiT4DiT --spot
python -m policy.test_source_parity DiT4DiT /path/to/upstream-checkout
python -m policy.DiT4DiT.test_pipeline
```
