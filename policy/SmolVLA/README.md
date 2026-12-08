# SmolVLA

[上游源码](https://github.com/huggingface/lerobot/tree/21179504f6dfd2a9feb582aa28a14aa6f8552f76) · [发布权重](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) · [版本与文件清单](release.json)

[smolvlm_with_expert.py](smolvlm_with_expert.py) 展开 SmolVLM 与动作专家如何共享前缀信息。[modeling_smolvla.py](modeling_smolvla.py) 将相机、指令、机器人状态编成条件，迭代更新带噪动作，最后裁出训练数据声明的维数。base 配置用 32 维内部槽位，对外返回 50 个六维动作。

在仓库根目录和 so101 环境执行，下载模型与分词器。完整数值对拍复用同一组归一化的合成观测和同一份初始噪声。

```bash
hf download lerobot/smolvla_base --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 --local-dir weights/smolvla_base
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --include '*.json' --local-dir weights/smolvlm_tokenizer
python -m policy.SmolVLA.test_parity --weights weights/smolvla_base --tokenizer weights/smolvlm_tokenizer --device cuda
```

[run_so101.py](run_so101.py) 是从原始输入到动作的离线例子。把下列文件换成自己录制的画面和与该权重配套的训练集 `meta/stats.json`；微调权重请同时替换 `--weights`。相机名必须对应配置，支持重复传入 `--image`。base 配置只编码实际提供的相机；如训练配置设置了 `empty_cameras`，模型按该数量加入带掩码的空白视角。

```bash
python -m policy.SmolVLA.run_so101 --device cuda \
  --weights weights/smolvla_base --tokenizer weights/smolvlm_tokenizer \
  --stats /path/to/dataset/meta/stats.json \
  --image observation.images.camera1=/path/to/frame.png \
  --state 0 0 0 0 0 0 --task "pick up the cube"
```

六个值依次表示肩部旋转、肩部抬升、肘部、腕部俯仰、腕部旋转和夹爪。脚本输出 JSON 的 `joint_names` 和反归一化后的 `action_chunk`，单位由训练集决定。发布的 base 覆盖多个数据源；真实任务须使用与训练时相同的关节标定、顺序、统计量和相机位置。本机在 RTX 4050 Laptop 上加载全部权重，与 LeRobot 对照得到 `[1,50,6]`，最大绝对误差 0。

在本次使用的 Python 3.12 环境，`multiprocess 0.70.19` 偶尔会在进程退出时向 stderr 打印 `ResourceTracker.__del__` 的清理异常。上述对照已在退出前完成，退出码为 0；单帧脚本的 stdout 可直接作为 JSON 解析。

从时间 1 的高斯噪声到时间 0 的动作，两个模型共用的逐步更新见 [Euler 采样循环](../flow_matching.py)。

## 检查权重

在仓库根目录运行。Python 示例使用的加载器是 `from policy.checkpoints import load_policy`，通用环境与验证方法见[项目首页](../../README.md)。

```bash
python -m policy.verify_checkpoint SmolVLA --spot
```
