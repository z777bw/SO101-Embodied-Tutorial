# policy/PI0 —— π0（pi-zero）的独立实现

把 lerobot 0.6.2 的 π0 抽成两份文件：**PaliGemma 主干** 与 **π0 新增部分**。
运行时不依赖 `lerobot` / `transformers` / `einops`，只需要
`torch / numpy / safetensors`（+ `sentencepiece` 用于文本分词）。

对应论文：*π0: A Vision-Language-Action Flow Model for General Robot Control*
（[2410.24164](https://arxiv.org/abs/2410.24164)），官方代码 <https://github.com/Physical-Intelligence/openpi>。

## 文件

| 文件 | 内容 |
| --- | --- |
| `paligemma.py` | **主干**：SigLIP 视觉塔（27 层 / 1152 宽 / patch14）、Gemma 语言塔（18 层 / 2048 宽）、PaliGemma 多模态投影，以及 `PaliGemmaWithExpertModel`——VLM 与动作专家逐层共享一次注意力（block-wise causal mask） |
| `modeling_pi0.py` | **π0 新增**：`PI0Config`、`state_proj`/`action_in_proj`/`action_out_proj`/`action_time_mlp_*`、`embed_prefix` / `embed_suffix`、流匹配 loss、10 步 Euler 采样、`PI0Policy`（图像预处理 + 动作队列）、权重加载 |
| `preprocessing.py` | Paligemma SentencePiece 分词、图像 resize+pad 到 224 并映射到 [-1,1]、MEAN_STD 归一化 |
| `test_parity.py` | 三层验证：tiny 数值对拍 / 真实 ckpt 结构校验 / 真实权重抽查 |
| `run_pi0.py` | 前向 / loss / 采样 / 动作队列 demo（有 14GB 权重就跑真实权重，否则默认 tiny 随机模型） |
| `README.md` | 本文件 |

`paligemma.py` 不含任何 π0 特化逻辑（可以单独用来做 PaliGemma 前向）；
`modeling_pi0.py` 不含任何 transformer 内部实现（只调用主干的 `forward`）。

## 快速开始

```python
from policy.PI0 import PI0Config, PI0Policy, PaligemmaTokenizer

cfg = PI0Config.from_yaml("config/PI0/pi0_base.yaml")
policy = PI0Policy(cfg)                       # 3.5B 参数，fp32 约 14GB
policy.eval()

tok = PaligemmaTokenizer("weights/pi0_tokenizer/paligemma_tokenizer.model", max_len=48)
batch = {
    "observation.images.base_0_rgb": img_base,    # (1,3,224,224)，[0,1]
    "observation.images.left_wrist_0_rgb": img_l,
    "observation.images.right_wrist_0_rgb": img_r,
    "observation.state": state,                   # (1,32) 不足补零
    **tok(["pick up the cube"]),                  # 语言 token + mask
}
actions = policy.predict_action_chunk(batch)      # (1, 50, 32)
```

命令行 demo（与 `run_act.py` / `run_dp.py` 同一套写法）：

```bash
# 默认：tiny 随机模型（~17M 参数），验证形状/流程/耗时
python -m policy.PI0.run_pi0 --tiny --chunk_size 20 --steps 4

# 有 14GB 权重时（本机内存不足会 OOM）
python -m policy.PI0.run_pi0 --weights weights/pi0_base

# 按 preset 建 3.5B 随机模型（需要 ~14GB 内存）
python -m policy.PI0.run_pi0 --base --preset config/PI0/pi0_base.yaml
```

输出示例（tiny，224×224，3 相机）：

```
task    : 'pick up the cube and put it in the bowl'
tokens  : torch.Size([1, 48]) valid=12
images  : 3 x (1, 3, 224, 224)  range=[0,1]
train loss = 2.5001  (227 ms)
chunk   : (1, 20, 32)  (4 步 Euler，13 ms，3 ms/step)
step 0: (1, 32) [-0.6921, 0.9964, -0.3218, -0.8013]
```

加载真实权重（默认按 `config.json` 建模型再灌权重；内存不够时可只加载子集）：

```python
from policy.PI0 import load_pi0
policy = load_pi0("weights/pi0_base", device="cpu")
policy = load_pi0("weights/pi0_base", device="cpu", only_keys=[r".*gemma_expert\..*"])
```

## 权重加载约定

* 参数名与官方 ckpt **逐字对齐**（`paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0...`），
  777 个张量、3,501,372,176 参数，`strict` 加载时 `missing / unexpected` 均为空；
* **词嵌入共享**：ckpt 只存 `paligemma.lm_head.weight`，`load_pi0_weights` 会用它补齐
  `language_model.embed_tokens.weight`（两者在模型里是同一条 `Parameter`）；
* 支持 `only_keys`（正则列表）做增量/分层加载——本机 15GB 内存装不下 14GB fp32 权重，
  这条路径用于"按层验证加载链路"。

## 与 lerobot / transformers 的差异

抽的是源码，不是运行时依赖；下面这些都是"照搬但去分支"的结果，逐条都被对拍覆盖：

1. **Gemma 词嵌入要乘 `sqrt(hidden)`**：transformers 用 `GemmaScaledWordEmbedding`，
   lerobot 的 `embed_language_tokens` 直接调用它。漏掉这一步会得到 0.33 量级的差异。
2. **RMSNorm 在 float32 里算**：`mean(x²)` 用 fp32，`* (1 + weight)` 之后再转回原 dtype。
3. **时间步正弦编码用 float64**（`get_safe_dtype`：只有 mps/xpu 退化为 float32）。
4. **模板里写死 8 头**：lerobot 的 `compute_layer_complete` 里 `reshape(..., 1 * 8 * head_dim)`
   是硬编码，所以对拍时 tiny 配置也必须 8 头。
5. **SigLIP 没有 pooling head**（`vision_use_head=False`），`get_image_features` 返回
   `projector(last_hidden_state)`；`PaliGemmaConfig` 会把 `projection_dim` 强行写回 2048。
6. **注意力掩码**：additive 4D，masked 位置是 `-2.3819763e38`（openpi 常量），
   `make_att_2d_masks` 用 `cumsum(att_masks)` 做块状因果。
7. **KV cache**：prefix 只算一次（`KVCache`），每个 denoise step 复制一份只读复用；
   suffix 的 K/V 与缓存的 prefix K/V 在序列维拼接（两侧共享同一次注意力）。

## 验证结果

本机：15GB 内存（可用 ~3GB）、6GB 显存，**装不下 14GB fp32 权重**，所以分三层验证：

### ① tiny 对拍（GPU，16.6M 参数，同一份权重喂两边）

```
参数量 mine=16,584,244  ref=16,584,244
[OK ] embed_prefix.embs        max|diff|=4.470e-08   (2,14,32)
[OK ] embed_prefix.pad_masks   max|diff|=0.000e+00
[OK ] embed_prefix.att_masks   max|diff|=0.000e+00
[OK ] embed_suffix.embs        max|diff|=0.000e+00   (2,5,32)
[OK ] loss(u_t - v_t)          max|diff|=2.384e-06
[OK ] sample_actions           max|diff|=2.384e-07
[OK ] text tower (no image)    max|diff|=0.000e+00   (2,6,32)   ← 纯文本塔逐位一致
[OK ] predict_action_chunk / select_action / 动作队列
```

图像路径的 4e-8 来自卷积/插值的归约顺序（我们和 transformers 用的是不同实现），
经过 2 层注意力放大到 loss 上的 2e-6；**纯文本路径是 0.0**，说明 transformer 部分完全一致。

### ② 真实 ckpt 结构校验（只读 header，不下载 14GB）

```
ckpt tensors: 777
[OK ] 键集与形状：ckpt=777 model=777 missing=0 extra=0 shape_mismatch=0
[OK ] 参数量: 3,501,372,176  约 14.01 GB (fp32) / 7.00 GB (bf16)
[OK ] 共享权重：embed_tokens.weight ↔ lm_head.weight
```

### ③ 真实权重抽查（按字节偏移只拉几 MB）

```
[OK ] state_proj.weight                        (1024,32)   mean=+0.0004 std=0.1851
[OK ] action_in_proj.bias                      (1024,)     mean=+0.0002 std=0.0135
[OK ] ...multi_modal_projector.linear.bias     (2048,)     mean=+0.0003 std=0.0310
[OK ] ...language_model.layers.0.self_attn.q_proj.weight (2048,2048) mean=+0.0000 std=0.0200
```

即：header 里的名字 → 我模型的模块 → 真实字节，这条链路是通的（`assign=True` 灌进 meta 模型）。

## 覆盖 / 未覆盖

* 覆盖：PaliGemma 前向（视觉 + 语言）、VLM/专家联合注意力（训练 + 推理两条路径）、
  prefix KV cache、flow-matching loss、Euler 采样、`select_action` 动作队列、
  图像预处理、SentencePiece 分词、权重加载（含 tied 与子集加载）。
* 未覆盖：训练循环 / 优化器 / FSDP / LoRA、RTC（real-time chunking）、π0.5 的 AdaRMS 与
  离散 state 输入、π0-FAST 的自回归头、bf16 全量权重端到端前向（本机内存不够）。

## 资产

| 路径 | 内容 | 大小 |
| --- | --- | --- |
| `weights/pi0_tokenizer/paligemma_tokenizer.model` | openpi 用的 SentencePiece 词表 | 4.3MB |
| `weights/pi0_base/`（未下载） | `lerobot/pi0_base` 的 `model.safetensors` | 14.01GB |

分词器与权重都在 `.gitignore` 里。
