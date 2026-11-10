# config/PI0 —— π0 预置配置

| 文件 | 模型 | state / action | 相机 | 备注 |
| --- | --- | --- | --- | --- |
| `pi0_base.yaml` | gemma_2b + gemma_300m，3.5B 参数 | 32 / 32（不足补零） | `base_0_rgb` + 左右腕，224×224 | 与 `lerobot/pi0_base` 的 config.json 一致 |

## 用法

```python
from policy.PI0 import PI0Config, PI0Policy, load_pi0, load_pi0_weights

cfg = PI0Config.from_yaml("config/PI0/pi0_base.yaml")   # 只读配置
policy = PI0Policy(cfg)                                  # 随机初始化（3.5B 参数，需要 ~14GB 内存/fp32）

# 已有权重：默认按 config.json 构造再灌权重
policy = load_pi0("weights/pi0_base", device="cpu")

# 内存不够时只加载一部分（按正则匹配 key），用于逐层验证加载链路
policy = load_pi0("weights/pi0_base", only_keys=[r"paligemma_with_expert\.gemma_expert\..*"])
```

## 和 ACT/DP 配置的差别

| | ACT | DP | **PI0** |
| --- | --- | --- | --- |
| 动作块 | `chunk_size=100` | `horizon=16` | `chunk_size=50` |
| 观测历史 | 1 帧 | 2 帧 | 1 帧 |
| 语言输入 | 无 | 无 | **必须**（`task` 文本，tokenizer_max_length=48） |
| 维度 | 与本体一致 | 与本体一致 | **固定 32**，不足补零 |
| 归一化 | 数据集 mean/std | 图像 MEAN_STD + 状态 MIN_MAX | 图像 IDENTITY（内部 `*2-1`）+ 状态/动作 MEAN_STD |

## 换本体（例如 SO-101）

1. `input_features` 的相机键名要换成数据集里的名字；相机数少于 3 时，多出来的键直接删掉，
   或者用 `empty_cameras: N` 给"全 -1 图像 + 0 mask"占位；
2. `observation.state` 的 shape 保持 `[32]`（π0 固定 32 维，超出会被 `pad_vector` 原样保留）；
3. `chunk_size` 可以改小（例如 20），但要注意 ckpt 的 `action_time_mlp_*` 与
   `action_in_proj` 与 `chunk_size` 无关，可以直接复用；
4. 归一化统计量用**本数据集**的（`meta/stats.json`），不要沿用 base 权重的 `norm_stats`。
