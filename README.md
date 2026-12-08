# SO101 具身智能学习手册

从一帧相机图像和一组关节读数出发，沿着预处理、模型前向和动作解码读代码。机械臂的电机编号与标定见[电机教程](setup_motor/TUTORIAL.md)，相机、状态、动作及统计量的存储见[数据集教程](dataset/README.md)。先学习模仿学习基线可以从 [ACT](policy/ACT/README.md)、[Diffusion Policy](policy/DP/README.md) 和 [π0](policy/PI0/README.md) 开始。

## 九个发布模型

每个模型目录都有中文阅读指南。表中数字是本地实现与指定发布权重逐项核对过名称和形状的张量数。最后一列给出另外执行的计算验证，区分了小模型和完整发布模型。

| 模型与代码 | 本次选用的权重 | 张量数 | 已运行的计算验证 |
| --- | --- | ---: | --- |
| [π0.5](policy/PI05/README.md) | LeRobot π0.5 base | 812 | 小模型与 LeRobot 对照流匹配损失、带相机掩码的 Euler 动作采样 |
| [OpenVLA](policy/OpenVLA/README.md) | OpenVLA 7B | 982 | 小模型与官方对照双视觉塔、语言 logits、自回归解码后的动作 |
| [SmolVLA](policy/SmolVLA/README.md) | LeRobot SmolVLA base | 500 | 完整权重，固定输入和噪声，与 LeRobot 比较全部 50 × 6 个动作值 |
| [Ctrl-World](policy/CtrlWorld/README.md) | DROID，checkpoint-10000 | 2,525 | 小型逐帧条件 U-Net 与官方对照，从 6 帧历史跑通 5 帧预测 |
| [DreamDojo](policy/DreamDojo/README.md) | 2B GR1 post-train，EMA teacher | 580 | 共享小型 Cosmos 主干比较官方动作条件分支，另对照 Wan 视频编解码 |
| [DreamZero](policy/DreamZero/README.md) | DreamZero-DROID | 2,146 | 小模型与官方对照动作编码器、带 KV cache 的视频与动作联合去噪 |
| [FastWAM](policy/FastWAM/README.md) | LIBERO，双相机 224 | 1,651 | 小模型与官方对照视频和动作专家共同计算的一步动作速度场 |
| [LingBot-VLA](policy/LingBotVLA/README.md) | LingBot-VLA 4B | 1,555 | 分组注意力与 SDPA 对照，共享小型视觉语言层与上游对照双专家及动作采样 |
| [DiT4DiT](policy/DiT4DiT/README.md) | LIBERO final model | 1,739 | 与官方对照动作专家采样，小型完整模型重载后从像素、文本和状态生成 8 × 8 动作 |

Ctrl-World 和 DreamDojo 接收动作，输出未来画面。可以把同一段录制轨迹送入世界模型，比较预测与实拍；动作策略则从观测预测控制量。DROID、GR1 和 LIBERO 各有相机布局、坐标系、夹爪定义和统计量，移植时需要明确对应关系。模型内部填充到 32、75 或 384 维的张量不能直接写入 SO101 六轴。

## 在本机复现

从仓库根目录运行。仓库内的 LeRobot 提供配置、数据和处理器等公用组件，数值对照时也充当独立参考。下列命令沿用本项目的 `so101` 环境，本次主要依赖版本为 Python 3.12、PyTorch 2.11、Transformers 5.5.4、Diffusers 0.39.0。OpenVLA 和 LingBot-VLA 需要不同的 Transformers 版本，对应指南给出了隔离环境命令。

```bash
conda activate so101
export PYTHONPATH="$PWD/lerobot/src${PYTHONPATH:+:$PYTHONPATH}"
python -m policy.PI05.test_parity
python -m policy.verify_checkpoint PI05 --spot
```

把最后一条的 `PI05` 换成表中链接指向的目录名即可校验其他模型。校验器在 meta 设备上构建模型，按 HTTP Range 读取固定 revision 的 safetensors 文件头、PyTorch ZIP 索引，或 PyTorch DCP 分片元数据。`--spot` 额外读取一个真实张量并装入对应层，DreamDojo 的抽查张量跨越八个分片。完整加载使用另外的入口。[结构和真实权重抽查](policy/verify_checkpoint.py) · [本地权重加载器](policy/checkpoints.py)

```python
from policy.checkpoints import load_policy

model = load_policy("SmolVLA", "weights/smolvla_base", device="cuda")
```

其他发布权重的下载位置、依赖资产和推理参数见各自指南。每个目录的 `release.json` 固定了参考代码的 commit、权重 revision、文件名和抽查参数名。数值对照使用与该 commit 匹配的上游 checkout；正常运行本地策略只需要权重和相应基础组件。

## SO101 离线入口

[SmolVLA 单帧推理](policy/SmolVLA/README.md) 接受相机图片、六轴状态、任务文本以及与权重配套的训练集统计量，输出带关节名的动作序列 JSON。本次在 RTX 4050 Laptop 上用完整权重、合成观测跑通了这个入口，并将模型输出与上游对齐。其余八项的验证范围见表。真机任务成功率、控制频率和跟踪误差仍需在具体机械臂、相机与任务上测量。

## 第二批模型与低内存验证

下列九份发布权重都已在 CPU 上逐项核对参数名称、形状，并分别装入一个真实参数。点击模型名可查看对应实现、输入输出、配套资产和加载方法。

| 模型 | 本次核对的发布版本 | 张量或数组数 | 建议先读的计算路径 |
| --- | --- | ---: | --- |
| [Motus](policy/Motus/README.md) | RoboTwin 2 | 5,431 | 视频、理解和动作三个分支如何共同去噪 |
| [VLA-JEPA](policy/VLAJEPA/README.md) | LeRobot 转换版 DROID 预训练 | 1,617 | Qwen 动作 token、动作头和未来视频特征预测 |
| [VPP2](policy/VPP2/README.md) | LIBERO，视频 10k 和动作 30k | 2,319 | 从冻结的视频专家读取特征，预测动作 |
| [AW-0](policy/AW0/README.md) | YAM 双臂与人类第一视角视频预训练 | 2,364 | 视频、代码和动作专家之间的注意力 |
| [PrismWAM](policy/PrismWAM/README.md) | LIBERO H16 | 2,476 | RGB 和深度共享 Transformer，动作读取深度特征 |
| [SLA](policy/SLA/README.md) | SLA_base，JAX/Orbax | 57 | π0.5 的图像 token 如何与空间教师特征对齐 |
| [Xiaomi Robotics-0](policy/XiaomiR0/README.md) | LIBERO，两份 safetensors 分片 | 932 | 视觉语言模型的 KV cache 如何进入动作 DiT |
| [InternW0-Δ](policy/InternW0Delta/README.md) | RoboDojo | 1,660 | 未来变化查询、冻结 VLM 和动作专家 |
| [OpenWAM-α](policy/OpenWAMAlpha/README.md) | Sim-LIBERO，step 10690 | 2,089 | 双专家联合注意力和 80 维统一动作空间 |

[VFlash](policy/VFlash/README.md) 提供 Eagle target、五层 drafter 和本地配对权重加载，已用小模型跑通重载和前向计算。作者仍将这两份预训练权重标为待发布。[GR00T 2](policy/GR00T2/README.md) 的官方页面将代码开放时间列为 2026 年 12 月，暂列阅读资料。

### 在 16 GiB Ubuntu 工作站上复现

从仓库根目录运行。脚本通过 systemd 限制整个验证进程组，内存硬上限为 2.25 GiB，禁用 GPU，并用文件锁逐个验证。每份大模型只读取权重索引和一个小张量。VFlash 使用临时生成的小模型。

```bash
conda activate so101
policy/verify_cpu.sh PrismWAM
policy/verify_cpu.sh InternW0Delta
python -m policy.test_release_sources
```

最后一条只读取固定版本的源码，用 Python 语法树对照十种模型的指定推理或对齐函数。权重检查、源码对照和小模型计算覆盖的范围分别见上表及各模型指南。SO101 真机运行还需要与目标机械臂匹配的动作表示、相机布局和归一化统计量。

**隔离依赖。** VLA-JEPA、VPP2、PrismWAM 和 InternW0-Δ 的结构验证使用现有 `so101` 环境。Motus、AW-0、Xiaomi Robotics-0、OpenWAM-α 和 VFlash 使用 Transformers 4.57.1。SLA 使用 JAX 0.5.3 和 Flax 0.10.2。在已激活的 `so101` 环境下可创建两个只读继承其 PyTorch 的虚拟环境。安装和验证不会改写 `so101` 的依赖。

```bash
env_root="$HOME/.cache/so101-policy-checks"
python -m venv --system-site-packages "$env_root/tf457"
"$env_root/tf457/bin/pip" install 'transformers==4.57.1' 'tokenizers==0.22.1' 'huggingface-hub<1' ftfy
SO101_VERIFY_PYTHON="$env_root/tf457/bin/python" policy/verify_cpu.sh Motus
SO101_VERIFY_PYTHON="$env_root/tf457/bin/python" policy/verify_cpu.sh VFlash

python -m venv --system-site-packages "$env_root/jax"
"$env_root/jax/bin/pip" install 'jax[cpu]==0.5.3' flax==0.10.2 orbax-checkpoint==0.11.13 tensorstore==0.1.74 augmax jaxtyping==0.2.36 beartype==0.19.0 'equinox<0.12.2' ml_collections
SO101_VERIFY_PYTHON="$env_root/jax/bin/python" policy/verify_cpu.sh SLA
```

在对应依赖环境中，`python -m policy.test_source_parity 模型名 上游仓库根目录` 会用相同的小尺寸输入和权重计算本地与上游的输出。第二批可对照 VPP2、PrismWAM、AW-0、InternW0-Δ 和 OpenWAM-α 的单个 Wan DiT 块，也可对照 VLA-JEPA 的动作头和 SLA 的对齐投影。命令中的模型名沿用上表链接的目录名。VLA-JEPA 可使用仓库自带的 `lerobot` 目录。独立运行 OpenWAM 上游代码还需在测试环境安装其 `modelscope` 依赖。
