# NVIDIA GR00T 2

截至 2026 年 11 月 24 日，NVIDIA 在 GR00T 2 项目页注明计划于 12 月开放代码。本仓库将它列为待接入项目。正式实现需要以公开源码和参数文件核对视频与动作的联合去噪、机器人专用动作头及权重布局。[官方项目与发布时间](https://research.nvidia.com/labs/gear/gr00t-2/)

阅读论文时可以沿着一次决策追踪数据。模型接收近期多视角视频、语言指令和机器人状态，同时预测未来视频与一段动作。不同机械本体使用相应的动作头。SO101 适配时需要确定单臂关节与夹爪的表示、动作时间步长和相机条件。论文还单独介绍了面向板载推理的 GR00T 2 Turbo。[技术报告](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf)
