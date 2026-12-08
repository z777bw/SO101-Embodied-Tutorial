# DreamZero

[上游源码](https://github.com/dreamzero0/dreamzero/tree/ab790c198fbce33503358efbbd4187ce9a89adf3) · [发布权重](https://huggingface.co/GEAR-Dreams/DreamZero-DROID/tree/96ad344138c66e82536422432ad742f015784942) · [版本与文件清单](release.json)

DROID 版本在一个因果 Wan 主干中共同预测动作与视频。[联合去噪主干](modules/wan_video_dit_action_casual_chunk.py) 展开视频 patch、动作和本体状态 token、分块注意力与 KV cache。[动作头](action_head/wan_flow_matching_action_tf.py) 负责图像与文本编码、正负条件、逐块采样和两个输出。模型结构由[本地配置](../../config/DreamZero/config.json) 实例化。

```python
model = load_policy("DreamZero", weights, device="cuda")
pred = model.lazy_joint_video_action(batch)
action_chunk, video_latents = pred.action_pred, pred.video_pred
```

`batch` 提供 DROID 预处理后的拼接相机帧 `images[B,T,H,W,3]`（uint8）、`state[B,1,64]`、`embodiment_id[B]`、`text` 与 `text_attention_mask`；启用 CFG 时还需 `text_negative`、`text_attention_mask_negative`。DROID 的腕部视角横向放大两倍，占据拼图上排；左、右外部视角分别位于下排。语言字段使用 google/umt5-xxl 词表，按上游的多视角任务提示分词。动作输出包含 24 个时间步和 32 个内部槽位，需要按训练数据模态配置解包和反归一化。视频输出是 latent，可用动作头里的 VAE 解码。相邻调用复用缓存，独立 episode 需要重置视频历史。

发布文件共十片，本地验证覆盖全部。CUDA 上的小模型与官方使用同一权重、首帧缓存、图像/文本条件和状态，对照视频速度场、动作速度场及更新后的缓存。完整 DROID 采样需要能容纳发布模型的 CUDA 设备。

## 获取完整策略权重

需要完整加载时，在 `so101` 环境执行以下命令。仅做结构验证可直接跳到下一节。

```bash
hf download GEAR-Dreams/DreamZero-DROID --revision 96ad344138c66e82536422432ad742f015784942 --include 'model-*.safetensors' '*.json' 'experiment_cfg/conf.yaml' --local-dir weights/DreamZero
```

## 检查权重

在仓库根目录运行。Python 示例使用的加载器是 `from policy.checkpoints import load_policy`，通用环境与验证方法见[项目首页](../../README.md)。

```bash
python -m policy.verify_checkpoint DreamZero --spot
python -m policy.test_source_parity DreamZero /path/to/upstream-checkout
```
