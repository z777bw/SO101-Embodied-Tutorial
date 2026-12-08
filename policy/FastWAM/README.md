# FastWAM

[上游源码](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4) · [发布权重](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705) · [版本与文件清单](release.json)

本目录接入原版 LIBERO checkpoint。[wan_video_dit.py](wan_video_dit.py) 和 [action_dit.py](action_dit.py) 分别定义视频与动作专家。[mot.py](mot.py) 把两套注意力投影放在共同的 token 序列上计算。[fastwam.py](fastwam.py) 的 `infer_action` 缓存首帧视频条件并更新动作，`infer_joint` 联合生成视频和动作。

原始 `.pt` 内有 `mot` 和 `proprio_encoder` 两组参数。完整像素推理另用 Wan2.2-TI2V-5B 的 VAE；在线文本输入还需对应的 T5 权重和 Wan tokenizer。可设置 `DIFFSYNTH_DOWNLOAD_SOURCE=huggingface`、`DIFFSYNTH_MODEL_BASE_PATH` 指定基础资产来源和缓存。已有文本特征时，加载器可设 `load_text_encoder=False`，用 `prompt=None, context=..., context_mask=...` 推理。

```python
model = load_policy("FastWAM", weights, device="cuda")
out = model.infer_action(prompt=instruction, input_image=two_camera_rgb,
                         proprio=normalized_state, action_horizon=32)
actions = out["action"]
```

该配置把两个 224×224 视角水平拼为 224×448 的图像，输入 `[1,3,H,W]` 的归一化图像和 8 维 proprio（末端位姿 6 维、夹爪状态 2 维），输出 32 步、每步 7 维（末端增量 6 维、夹爪 1 维）。归一化用发布包中的 min/max 统计。用于 SO101 前需要对齐末端控制或重训六维关节动作头及 proprio 投影。数值对照覆盖从首帧 latent、文本及动作噪声经过两位专家得到速度场的一步。

## 获取完整策略权重

需要完整加载时，在 `so101` 环境执行以下命令。仅做结构验证可直接跳到下一节。

```bash
hf download yuanty/fastwam --revision 8eaceeb24c3cc92ff2a9c9a9d266a4941b836705 --include libero_uncond_2cam224.pt libero_uncond_2cam224_dataset_stats.json --local-dir weights/FastWAM
```

## 检查权重

在仓库根目录运行。Python 示例使用的加载器是 `from policy.checkpoints import load_policy`，通用环境与验证方法见[项目首页](../../README.md)。

```bash
python -m policy.verify_checkpoint FastWAM --spot
python -m policy.test_source_parity FastWAM /path/to/upstream-checkout
```
