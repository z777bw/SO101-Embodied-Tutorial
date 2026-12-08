# DreamDojo

[上游源码](https://github.com/NVIDIA/DreamDojo/tree/02f119b759d5c7f84a399fdeea3c6e82e7ed6cff) · [发布权重](https://huggingface.co/nvidia/DreamDojo/tree/89d029e10816d2995d700cb8ba06f171e0504203) · [版本与文件清单](release.json)

选用 GR1 的 2B 后训练 teacher 和 EMA 权重。[action_dit.py](action_dit.py) 把四个连续动作拼成一个 latent 时间步的条件；两路 MLP 分别调制时间嵌入和 AdaLN。[cosmos_dit.py](cosmos_dit.py) 展开单设备 Cosmos DiT、三维 RoPE 和注意力。[rollout.py](rollout.py) 实现 guidance=0 的 Flow-UniPC 采样，首帧用观测约束。[video.py](video.py) 用仓库内共享的 Wan 2.1 VAE 在像素与 latent 之间转换。

下载 `2B_GR1_post-train/iter_000050000/model/` 下的 `.metadata` 和全部 `.distcp`，将这个 **model 目录**传给加载器。RGB 推理另外需要原始 `Wan2.1_VAE.pth` 和发布者使用的 Cosmos Reason1 文本嵌入（例如其交互示例的 `cr1_dreamdojo_text_embeddings.pt`）。输入为首帧 RGB `[B,3,H,W]`（[-1,1]）、已按 GR1 布局编码的 `[B,12,384]` 动作、`[B,L,100352]` 文本特征。示例输出含首帧的 13 帧视频。

```python
from policy.DreamDojo.video import load_vae, predict_video

teacher = load_policy("DreamDojo", dcp_model_dir, device="cuda")
vae = load_vae(vae_path, device="cuda")
video = predict_video(teacher, vae, first_rgb, gr1_actions, text_context)
```

做 SO101 实验需要定义自己的动作条件编码并适配权重，GR1 的 384 个输入槽含其身体动作表示。对照测试覆盖条件注入、首帧约束和动作变化的影响；小型编解码对照覆盖单帧编码与 13 帧解码。

## 获取完整策略权重

需要完整加载时，在 `so101` 环境执行以下命令。仅做结构验证可直接跳到下一节。

```bash
hf download nvidia/DreamDojo --revision 89d029e10816d2995d700cb8ba06f171e0504203 --include '2B_GR1_post-train/iter_000050000/model/*' --local-dir weights/DreamDojo
```

## 检查权重

在仓库根目录运行。Python 示例使用的加载器是 `from policy.checkpoints import load_policy`，通用环境与验证方法见[项目首页](../../README.md)。

```bash
python -m policy.verify_checkpoint DreamDojo --spot
python -m policy.DreamDojo.test_parity /path/to/DreamDojo
```
