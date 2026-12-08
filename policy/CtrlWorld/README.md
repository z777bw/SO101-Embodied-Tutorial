# Ctrl-World

[上游源码](https://github.com/distanceLu/Ctrl-World/tree/195e98a5fb288b0fe4818a523f434c2cf1e4a269) · [发布权重](https://huggingface.co/yjguo/Ctrl-World/tree/8cf814693f411962dc866a2ddb5b785afd17a93a) · [版本与文件清单](release.json)

[ctrl_world.py](ctrl_world.py) 先把 DROID 动作轨迹逐帧投影成条件 token，也可叠加 CLIP 的指令嵌入。[pipeline_ctrl_world.py](pipeline_ctrl_world.py) 在每个去噪步拼入历史和当前画面，再调用[带逐帧交叉注意力的时空 U-Net](unet_spatio_temporal_condition.py)。

`encode_pixels_to_latents` 接受 `[B,F,3,H,W]` 的 RGB，值域为 [-1,1]。按发布数据顺序分别编码各相机并沿 latent 高度拼接。传入当前 latent `[B,4,Hl,Wl]`、六帧历史 `[B,6,4,Hl,Wl]` 和按 DROID 状态 p01/p99 归一化的 `[B,11,7]` 轨迹，返回五帧未来 latent。每台相机的 latent 要沿高度拆开，再用 VAE 解码。

```python
model = load_policy("CtrlWorld", weights, device="cuda")
future = model.predict_latents(current_latent, history_latents, normalized_poses)
```

文本条件可在加载时传入 `tokenizer=AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")`。作为 SO101 学习实验，可以先回放一段记录的动作和画面。将 SO101 的六个舵机读数转为该权重期待的 DROID 位姿及夹爪语义，或用 SO101 视频重新训练动作条件分支。已对照小型 U-Net 的逐帧输出，也用实际推理入口跑通了两步去噪和五帧预测。

## 获取完整策略权重

需要完整加载时，在 `so101` 环境执行以下命令。仅做结构验证可直接跳到下一节。

```bash
hf download yjguo/Ctrl-World --revision 8cf814693f411962dc866a2ddb5b785afd17a93a --include checkpoint-10000.pt --local-dir weights/CtrlWorld
```

## 检查权重

在仓库根目录运行。Python 示例使用的加载器是 `from policy.checkpoints import load_policy`，通用环境与验证方法见[项目首页](../../README.md)。

```bash
python -m policy.verify_checkpoint CtrlWorld --spot
python -m policy.test_source_parity CtrlWorld /path/to/upstream-checkout
```
