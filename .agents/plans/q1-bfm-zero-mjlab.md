# RLinf 原生集成 BFM-Zero（FB-CPR-Aux）+ 独立 MJLab + 启元 Q1 实施方案

## 1. 目标与边界

- **核心目标**：不依赖 UFO 框架，直接在 RLinf 架构内原生实现 **BFM-Zero（FB-CPR-Aux）** 算法与 **独立 MJLab** GPU 仿真后端，接入 **启元 Q1（22 DoF）** 本体及 `/data/kk/data/blinkmimic_q1/20261107` 动作数据（含步态 `walk`/`run`/`command`、起身 `fallAndGetUp`/`floor`、舞蹈 `dance`），并拉起容器在 **GPU 1 & GPU 2** 上完成单元测试、多卡分布式验证与 Q1 BFM-Zero 训练闭环。
- **明确不做**：
  - 不接入 `rlinf/robotics/`（真机层暂不启用）。
  - 不改造 EmbodiedBein 控制面、不扩展 `eb-collector`；指标严格按 RLinf 原生 `MetricLogger`（TensorBoard / W&B / SwanLab）输出。
  - 零 `ufo` 包导入依赖；外部数据目录 `/data/kk/data` 只读挂载。

## 2. 启元 Q1 本体与数据契约

源资产根目录：`/data/kk/data/blinkmimic_q1/20261107`（只读）

| 项目 | 冻结规格 |
|---|---|
| MJCF 模型 | `robot/q1.xml`（`nq=29`, `nv=28`, `nu=0`, `nbody=27`, `njnt=23`） |
| 硬件 PD 标定 | `hardware/body_training_reference.json`（22 关节 `kp`, `kd`, `home_rad`, `software_effort_limit_nm`） |
| 自由度与顺序（22 DoF） | 左腿 6 (`left_hip_{pitch,roll,yaw}`, `left_knee`, `left_ankle_{pitch,roll}`) + 右腿 6 + 腰部 2 (**`waist_roll_joint`, `waist_yaw_joint`**) + 左臂 4 + 右臂 4 |
| 物理与控制频率 | `physics_dt = 0.002`（500 Hz），`decimation = 10` → `policy_hz = 50 Hz` |
| 执行器与动作映射 | MJLab `BuiltinPositionActuatorCfg(stiffness=kp, damping=kd, effort_limit=software_effort_limit_nm, armature=0.002)`；动作 `q_target = q_default + clip(action, -1, 1) * action_scale`（`action_scale = 0.25` 或按配置） |
| 关键刚体与碰撞 | `root_body = pelvis`，`anchor_body = torso_link`，足底碰撞体 `^(left|right)_foot[1-7]_collision$`，初始高度 `0.42 m` |
| 动作数据格式 | `manifest.json` + `motions/*.csv`（30 Hz 无表头 29 列：`pos(3), quat_xyzw(4), q(22)`）；覆盖步态（`walk*`/`run*`/`sprint*`/`standing`/`command_*`）、起身（`fallAndGetUp*`/`floor`）、舞蹈（`dance*`） |

## 3. RLinf 架构落位与模块设计

### 3.1 独立 MJLab 仿真层（`rlinf/envs/sim/mjlab/`）
1. **`rlinf/envs/__init__.py` & `rlinf/envs/action_utils.py`**
   - 在 `SupportedEnvType` 新增 `MJLAB = "mjlab"`，在 `get_env_cls()` 增加懒加载分支（不引入全局强依赖）。
   - 在 `prepare_actions()` 增加 `mjlab` 分支。
2. **`rlinf/envs/sim/mjlab/q1_spec.py`**
   - 冻结 Q1 22-DoF 关节名、默认站姿、PD 增益加载与校验、`mjlab.entity.EntityCfg` 构建函数。
3. **`rlinf/envs/sim/mjlab/motion_lib.py`**
   - 无 UFO 依赖的 Q1 动作数据加载与校验器：
     - 支持按类别筛选（如 `walk` / `getup` / `dance` / `standing` / `command`）及最大片段数限制，方便快速验证与全量训练切换；
     - 读取 `manifest.json` 与 CSV（`xyzw → wxyz` 四元数转换、30 Hz → 50 Hz 线性 + SLERP 插值、有限差分计算线速度/角速度/关节速度）；
     - 基于 `mujoco.mj_forward` 计算全帧 FK（`body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`），并支持磁盘缓存（`.pt`）加速二次启动；
     - 构造参考状态观测（无噪声，与仿真观测完全同构）用于 `ExpertTrajectoryBuffer` 与 Tracking 评估。
4. **`rlinf/envs/sim/mjlab/mjlab_bfm_env.py`**
   - 继承 `gymnasium.Env`，实现 GPU 向量化 Q1 MJLab 环境：
     - 观测字典（全 GPU 张量）：
       - `state` (50): `[q - q_default (22), dq (22), projected_gravity_b (3), root_ang_vel_b (3)]`（带可配置 scale 与观测噪声）
       - `last_action` (22): 上一步动作
       - `history_actor` (`history_len * 72`, 默认 `4 * 72 = 288`): 最近 `history_len` 帧 `[state, last_action]`
       - `privileged_state`: `[root_lin_vel_b (3), root_height (1), local_body_pos (3*K), local_body_vel (3*K), q_minus_default (22), dq (22), projected_gravity_b (3), root_ang_vel_b (3)]`（`K=14` 个 tracked bodies → 138 维）
     - 辅助奖励 `aux_rewards`（逐项返回于 `info["aux_rewards"]`）：动作变化率平滑惩罚、关节位置软限位惩罚、关节力矩/能耗惩罚、躯干倾角/存活项。
     - 复位支持 RSI（Reference State Initialization，从 `MotionLib` 采样时刻初始化 `root_pose`/`root_vel`/`joint_pos`/`joint_vel`）与默认站立复位混合。
     - 严格区分 `terminated`（跌倒/高度过低/非有限状态，用于 Bellman bootstrapping 掩码）与 `truncated`（episode 超时，不截断 bootstrapping）。

### 3.2 BFM-Zero（FB-CPR-Aux）模型层（`rlinf/models/embodiment/bfm_zero/`）
1. **`rlinf/config.py` & `rlinf/models/__init__.py`**
   - 注册 `SupportedModel.BFM_ZERO_POLICY = "bfm_zero_policy"` 至 `EMBODIED_MODEL` 与 `_MODEL_REGISTRY`。
2. **`rlinf/models/embodiment/bfm_zero/networks.py`**
   - `DictObsNormalizer`（在线 RunningMeanStd，支持 DDP buffer 同步与 eval 冻结）与 `ScalarNormalizer`（辅助奖励归一化）；
   - `ResidualMLP` / 集成 `ParallelResidualMLP`（基于 `torch.vmap` 或 batched bmm，高效计算双集成 `ForwardMap` 与 `Critic`）；
   - `BackwardMap` $B(s) \to \mathbb{R}^{d_z}$ + `project_z`（$\sqrt{d_z} \cdot \text{L2Norm}$）；
   - `ForwardMap` $F(s, a, z) \to \mathbb{R}^{d_z}$；
   - `ConditionalActor` $\pi(a \mid s, z)$（截断高斯 / tanh 均值）；
   - `Discriminator` $D(s, z)$（输出 logits，判别器奖励 $r_D = \text{clip}(\log \frac{\sigma(d)}{1-\sigma(d)})$）；
   - `SharedCritic`（共享 trunk + `head_disc` / `head_aux`）与独立双 `Critic`。
3. **`rlinf/models/embodiment/bfm_zero/bfm_zero_policy.py`**
   - 继承 `BasePolicy`，聚合上述全部网络，提供：
     - `act(obs, z, deterministic=False)` / `predict_action_batch(...)`
     - `backward_map(obs)`、`sample_z(batch_size, device)`、`project_z(z)`
     - `tracking_inference(ref_obs)`、`goal_inference(goal_obs)`、`reward_inference(obs, reward)`。
4. **`rlinf/models/embodiment/bfm_zero/buffers.py`**
   - `ZBuffer`：GPU 环形潜向量缓冲，支持混合采样；
   - `ExpertTrajectoryBuffer`：从 `MotionLib` 构建的 GPU 离线参考轨迹缓冲，支持均匀/分段采样 `(obs, next_obs)`；
   - `BFMReplayBuffer`：固定容量 GPU 环形在线转移缓冲（显式配置容量以严格控制 24 GiB 显存占用），支持单卡/多卡独立分片保存与加载。

### 3.3 RLinf Worker、Runner 与入口接线
1. **`rlinf/workers/actor/bfm_zero_worker.py`（`BFMZeroWorker(Worker)`）**
   - 每个 GPU rank 由 RLinf `Cluster` + `HybridComponentPlacement` 独立调度，使用 `self.torch_platform` 管理设备。
   - 多卡采用 PyTorch DDP/NCCL（梯度 `all_reduce` + `obs_normalizer`/`aux_reward_normalizer` buffer 跨 rank 均值同步）。
   - 核心算法更新顺序严格对齐 FB-CPR-Aux：
     1. 采样 online + expert batch，更新 `obs_normalizer`；
     2. 计算 `expert_z = project_z(B(expert_next_obs))`；
     3. 更新 `Discriminator`（含 WGAN-GP 梯度惩罚，FP32 eager）；
     4. 混合采样 `z`（`ZBuffer` / 随机超球面 / `expert_z` / `B(train_next_obs)`）写入 `ZBuffer`，按 `relabel_ratio` 重标记 `train_z`；
     5. 更新 `ForwardMap` & `BackwardMap`（FB Bellman loss + Orthonormality 正则 + 可选 Q 回归项）；
     6. 更新 `Critic`（判别器奖励）与 `AuxCritic`（归一化辅助奖励），或 `SharedCritic` 联合更新；
     7. 冻结 Critic 更新 `Actor`（最大化 $F^\top z + w_d Q_{\text{disc}} + w_a Q_{\text{aux}}$）；
     8. Target 网络 EMA 软更新 + 全参数有限性校验。
   - 提供 `init_worker()`、`collect_and_update(num_collect_steps, num_updates)`、`evaluate_tracking()`、`save_checkpoint(save_dir, step)`、`load_checkpoint(load_dir)`。
2. **`rlinf/runners/bfm_zero_runner.py`（`BFMZeroRunner`）**
   - 遵循 RLinf Runner 规范：驱动 `BFMZeroWorker` 组完成 warmup → 循环训练 → 周期 tracking 评估 → 周期 checkpoint 保存；
   - 统一通过 RLinf 原生 `MetricLogger` 输出全部训练/辅助奖励/评估/吞吐标量指标（TensorBoard / W&B / SwanLab），并用 `print_metrics_table` 打印控制台进度表。
3. **`examples/embodiment/train_embodied_agent.py` & Hydra 配置**
   - 在 `train_embodied_agent.py` 中增加 `cfg.algorithm.loss_type == "bfm_zero"` 分支：直接启动 `BFMZeroWorker` 与 `BFMZeroRunner`（不创建多余的 `EnvWorker`/`RolloutWorker`，避免高频 50 Hz GPU 张量经 Ray 序列化损耗）。
   - 新增静态 Hydra 配置：
     - `examples/embodiment/config/env/mjlab_q1.yaml`
     - `examples/embodiment/config/mjlab_bfm_zero_q1.yaml`

## 4. 验证与训练执行计划（GPU 1 & GPU 2）

1. **CPU 单元测试（无 GPU 可跑）**：
   - `tests/unit_tests/test_bfm_zero.py`：覆盖 `BFMZeroPolicy` 前向/投影、所有 5/6 个 loss 与梯度更新、WGAN-GP、EMA target 更新、`ZBuffer`/`BFMReplayBuffer`/`ExpertTrajectoryBuffer`、checkpoint 保存与完整恢复、以及与 FB-CPR-Aux 公式对齐的数值检验。
   - `tests/unit_tests/test_mjlab_q1.py`：覆盖 Q1 22-DoF 契约、CSV/manifest 解析、30→50 Hz 插值与 MuJoCo FK 精度校验。
2. **2-GPU 容器集成验证（`--gpus '"device=1,2"'`，镜像 `eb/rlinf-pbfm:rpo-depth-recovery-v3`）**：
   - 验证容器内 `torch` / `ray` / `mjlab` / `mujoco` / `rlinf` 仅可见 2 张 GPU（物理 GPU 1 & 2），且不触碰 GPU 0 和 GPU 3。
   - 运行 `pytest tests/unit_tests/test_bfm_zero.py tests/unit_tests/test_mjlab_q1.py`。
   - 启动 **2-GPU Q1 BFM-Zero 训练**（加载 `/data/kk/data/blinkmimic_q1/20261107` 中的步态 + 起身 + 舞蹈动作集）：
     - 先跑通短训（如 100+ optimizer updates），核验：双卡 NCCL 同步、真实参数更新、所有 loss 有限、TensorBoard `tfevents` 指标产出、完整 checkpoint 保存与断点恢复、Tracking 评估指标输出与显存峰值安全。
     - 确认稳定后继续扩大训练步数观察趋势与指标变化。
