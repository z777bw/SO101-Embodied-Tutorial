# π0.5

[上游源码](https://github.com/huggingface/lerobot/tree/21179504f6dfd2a9feb582aa28a14aa6f8552f76) · [发布权重](https://huggingface.co/lerobot/pi05_base/tree/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0) · [版本与文件清单](release.json)

从 [processor_pi05.py](processor_pi05.py) 看一个容易漏掉的步骤。处理器先按数据集统计量归一化关节状态，按配置将其量化到 256 档并拼进任务提示，再交给 PaliGemma 分词器。[pi_gemma.py](pi_gemma.py) 定义条件 RMSNorm 和 Gemma 变体；[modeling_pi05.py](modeling_pi05.py) 将图像与语言前缀、带时间条件的动作专家连起来，并实现流匹配损失和 Euler 采样。

本次采用 LeRobot 的 PyTorch base 格式。默认有三个 224×224 相机位置，状态和动作槽各 32 维，输出 50 步。可通过 `make_pi05_pre_post_processors(config, dataset_stats)` 构建处理器；SO101 微调时在配置里声明实际相机和六维状态、动作，并保存配套的归一化统计量。发布文件省略的共享词嵌入由加载器从语言输出矩阵恢复。

```python
model = load_policy("PI05", weights, device="cuda")
actions = model.predict_action_chunk(processed_batch)
```

`python -m policy.PI05.test_parity` 对照仓库内固定版本的 LeRobot，固定了图像、状态提示 token、时间和噪声，覆盖缺失相机掩码。小模型损失和采样结果最大绝对误差均为 0。

从时间 1 的高斯噪声到时间 0 的动作，两个模型共用的逐步更新见 [Euler 采样循环](../flow_matching.py)。

## 获取完整策略权重

需要完整加载时，在 `so101` 环境执行以下命令。仅做结构验证可直接跳到下一节。

```bash
hf download lerobot/pi05_base --revision 22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0 --include 'model.safetensors' '*.json' --local-dir weights/PI05
```

## 检查权重

在仓库根目录运行。Python 示例使用的加载器是 `from policy.checkpoints import load_policy`，通用环境与验证方法见[项目首页](../../README.md)。

```bash
python -m policy.verify_checkpoint PI05 --spot
```
