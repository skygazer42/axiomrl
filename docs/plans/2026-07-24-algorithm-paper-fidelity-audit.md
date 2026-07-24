# 算法代码与论文一致性静态审计

审计日期：2026-07-24
代码基线：`dee82166d422` 加当前工作区
范围：注册表中的 86 个算法名，沿 `registry → loader/model → algorithm.update → trainer/data` 做静态追踪。

## 结论

**不是 86 个都可以称为论文真实复现。** 当前代码库更准确的说法是：它同时包含论文核心算法、删减版、组合变体和仅受论文启发的实验实现。

| 等级 | 数量 | 含义 |
|---|---:|---|
| A — 核心一致 | 33 | 论文或已定义方法的辨识性更新机制及必要训练路径存在 |
| B — 部分实现 | 27 | 核心机制存在，但缺少论文中重要的系统、架构、目标或训练细节 |
| C — Lite / 论文启发 | 14 | 仅保留局部想法，算法名明显强于实际实现 |
| N — 非单一论文复现 | 12 | 工程组合或派生变体，没有唯一论文可据以宣称“忠实复现” |

这里的 **A 也不代表结果复现**：本次没有按原论文环境、预处理、训练预算和多随机种子重跑分数，也没有与作者代码逐张量对齐。因此目前 **0 个算法获得“论文结果已复现”认证**。

## 判定方法

每项检查四层：

1. 论文的辨识性机制是否存在，例如 PPO clip、IMPALA V-trace、IQL expectile、BEAR MMD、MuZero MCTS。
2. 机制是否真正接入训练器和数据流，而不只是存在一个同名类或损失函数。
3. 论文不可缺少的系统/模型结构是否被替换，例如分布式 actor–learner、RSSM、扩散模拟器、Transformer、多任务路由。
4. 默认配置是否能形成论文所需的问题设定，例如 GAIL 是否真的读取专家演示。

静态审计不能证明收敛、分数或数值完全一致；这些必须由 canonical benchmark 与作者实现对照补齐。

## 最高风险发现

### 1. 世界模型系列多数不是对应论文实现

- `dreamer` 的世界模型是 `NatureCNN + Embedding + GRUCell` 的确定性状态模型（`src/axiomrl/models/dreamer.py:25-73`），没有论文的随机 RSSM 后验/先验和 KL 目标。策略更新又把动力学放在 `no_grad` 中，使用 REINFORCE（`src/axiomrl/algorithms/dreamer.py:66-105`），而原始 [Dreamer](https://arxiv.org/abs/1912.01603) 的关键是沿想象轨迹传播解析梯度。
- `dreamerv3` 只在上述基类上加入 symlog/unimix 等局部项，不具备 [DreamerV3](https://arxiv.org/abs/2301.04104) 的完整离散 RSSM、分布型预测目标和训练配方。
- `diamond` 是 Dreamer 解码结果上的小型去噪辅助项，不是 [DIAMOND](https://arxiv.org/abs/2405.12399) 的扩散环境模拟器，也没有“策略完全在扩散世界模型中训练”的路径。
- `gumbel_muzero` 先运行普通 MuZero MCTS，再对访问概率做一次 Gumbel-max（`src/axiomrl/algorithms/gumbel_muzero.py:42-56`）；没有论文的无放回动作筛选、Sequential Halving 和 completed-Q 改进策略。对应原论文为 [Policy Improvement by Planning with Gumbel](https://openreview.net/forum?id=bERaNdoegnO)。
- `jowa` 实际是在线 CNN Double DQN 加一步重建、奖励和一致性损失（`src/axiomrl/algorithms/jowa.py:44-109`）；[JOWA](https://arxiv.org/abs/2410.00564) 是基于 60 亿 token、多 Atari 游戏离线预训练、共享 Transformer 和规划的系统。

### 2. “分布式算法”只实现了学习公式，没有论文系统

- `impala` 有 V-trace（`src/axiomrl/algorithms/impala.py:13-60`），但训练器在一个进程里用 vector env 收集后立即更新（`src/axiomrl/runtime/impala_trainer.py:148-209`），没有 [IMPALA](https://arxiv.org/abs/1802.01561) 的解耦 actors/learner。
- `apex_dqn`、`appo`、`d4pg`、`r2d2` 也没有论文级分布式 actor–learner。比如 D4PG 使用本地 `ReplayBuffer` 和 vector env（`src/axiomrl/runtime/d4pg_trainer.py:100-189`），且没有论文常用的 n-step/PER 路径。

### 3. 几个名称会直接误导使用者

- `gail` 现在要求显式配置专家数据来源；缺失 `expert_dataset_kind` 会报错，显式选择 `random` 也会警告它只适合 smoke test（`src/axiomrl/runtime/gail_trainer.py:160-179`）。真实运行仍必须提供 [GAIL](https://arxiv.org/abs/1606.03476) 所需的 `npz` / Minari 专家演示。
- `rainbow_dqn` 的 learner 本身只是 Double DQN（`src/axiomrl/algorithms/dqn.py:202-217`）；运行时补上 dueling、noisy、PER 和 n-step，但没有 [Rainbow](https://arxiv.org/abs/1710.02298) 的 C51 分布型价值头。
- `agent57` 是 R2D2 加 RND（`src/axiomrl/algorithms/agent57.py:17-64`），缺少 [Agent57](https://arxiv.org/abs/2003.13350) 的 NGU 式 episodic novelty、探索策略族和自适应 meta-controller。
- `spr` 只做一步 latent cosine prediction（`src/axiomrl/algorithms/spr.py:64-77`），不是 [SPR](https://arxiv.org/abs/2007.05929) 的完整多步预测与 Rainbow 训练栈。

### 4. 经典和离线 RL 更接近论文核心，但仍不能称为结果复现

PPO 的 clipped surrogate、TRPO 的约束步、PPG 的辅助阶段、IQL 的 expectile 与优势加权回归、XQL 的 Gumbel 回归、BCQ 的 VAE + perturbation、BEAR 的 MMD、CQL 的 conservative penalty 都确实进入了更新路径。主要差距是论文配方、网络细节、采样方式、约束自适应和 canonical benchmark 尚未对齐。

SAC 家族已修正为由当前策略产生下一动作、只软更新 target critics（`src/axiomrl/algorithms/sac.py:72-76,121-123`）。同一修正覆盖 RLPD、TQC、REDQ、EDAC、DrQ、CURL、CQL、Cal-QL、AWAC、BEAR、CRR 和 Discrete SAC。

## 86 项逐项结果

### On-policy

| 注册名 | 等级 | 代码审计结论 |
|---|---|---|
| `a2c` | A | 同步 rollout、优势/回报、actor/critic/entropy 联合更新完整 |
| `ars` | B | 镜像扰动、top directions、reward 标准差存在；缺论文的观测归一化，默认网络也不等同原论文线性策略 |
| `openai_es` | B | antithetic 扰动与 centered ranks 存在；无论文的共享噪声表、分布式系统和 Adam 配方 |
| `impala` | B | V-trace 正确接入；无解耦分布式 actor–learner |
| `appo` | N | 本地 V-trace + PPO clip 的工程组合；不是可唯一核对的完整异步论文系统 |
| `ppo` | A | clipped surrogate、value loss、entropy、minibatch/epoch 路径存在 |
| `gail` | B | 判别器奖励与 PPO 存在；真实训练强制显式选择专家数据，随机数据仅保留为带警告的 smoke 模式；策略优化器仍不是原论文 TRPO |
| `ppg` | A | PPO policy phase、独立 auxiliary phase、行为克隆 KL 均存在 |
| `trpo` | A | surrogate、KL/Hessian-vector product、共轭梯度和 line search 存在 |

### Value-based

| 注册名 | 等级 | 代码审计结论 |
|---|---|---|
| `dqn` | A | replay、target network、TD target 和 epsilon-greedy 路径完整 |
| `jowa` | C | 在线 CNN DQN + 单步辅助世界模型；无离线多游戏 Transformer、海量预训练和论文规划器 |
| `spr` | C | 只有一步 latent cosine loss；无完整多步 SPR/Rainbow 栈 |
| `apex_dqn` | B | n-step、PER、actor epsilon schedule 存在；无 Ape-X 分布式 actor/learner 系统 |
| `c51_dqn` | A | 固定 support、categorical projection 和 cross-entropy 更新存在 |
| `n_step_dqn` | A | n-step return 真正由数据流生成并进入 DQN target |
| `expected_sarsa` | N | Expected-SARSA target 机制存在，是本库 DQN 派生路径而非完整独立复现实验 |
| `expected_double_dqn` | N | Expected target 与 Double selection 的本库组合 |
| `boltzmann_dqn` | N | Boltzmann action/target 变体，非唯一 canonical 论文实现 |
| `boltzmann_double_dqn` | N | Boltzmann 与 Double DQN 的组合变体 |
| `mellowmax_dqn` | N | mellowmax backup 存在；为 DQN 机制变体 |
| `soft_dqn` | N | soft Bellman backup 存在；实现名称不能唯一映射一篇论文 |
| `soft_double_dqn` | N | soft backup 与 Double selection 的组合变体 |
| `advantage_learning_dqn` | A | advantage-learning target 修正进入更新路径 |
| `persistent_advantage_learning_dqn` | A | persistent advantage 修正进入 target |
| `munchausen_dqn` | A | log-policy reward augmentation 与 soft target 存在 |
| `munchausen_double_dqn` | N | Munchausen 与 Double DQN 的组合变体 |
| `cql_dqn` | B | 离散 conservative penalty 存在，但走在线 DQN 训练流，不是离线 CQL 复现实验 |
| `cql_double_dqn` | B | 同上，再叠加 Double selection |
| `clipped_double_dqn` | N | twin/min target 的工程变体，无唯一论文复现对象 |
| `hysteretic_dqn` | B | 非对称正/负 TD 学习率存在；当前是单智能体 DQN 流，不是常见协作 MARL 设定 |
| `noisy_dqn` | A | loader 选用 factorized noisy layers，训练时确实重置噪声 |
| `prioritized_dqn` | A | proportional PER、importance weights 与 priority 回写完整接入 |
| `rainbow_dqn` | B | Double、dueling、noisy、PER、n-step 存在；缺 C51，不能称完整 Rainbow |
| `qr_dqn` | A | quantile Huber regression 与 target quantiles 存在 |
| `iqn` | A | 随机 quantile fractions、cosine embedding 和 quantile loss 存在 |
| `fqf` | B | fraction proposal 与 quantile loss 存在；fraction gradient 明确是近似实现（`src/axiomrl/algorithms/fqf.py:50-64`） |
| `double_dqn` | A | online argmax + target evaluation 正确分离 |
| `dueling_dqn` | A | value/advantage 分支及聚合网络由 loader 实际启用 |
| `drqn` | A | LSTM Q-network、序列 mask 与 recurrent replay 路径存在 |
| `r2d2` | B | recurrent replay、sequence priority、stored initial state 和 n-step 路径存在；无分布式 actors、burn-in 与论文完整 target 变换 |
| `agent57` | C | 仅 R2D2 + RND；缺 NGU episodic novelty、policy family、meta-controller |

### Actor-critic / online off-policy

| 注册名 | 等级 | 代码审计结论 |
|---|---|---|
| `sac` | A | twin Q、当前 stochastic actor 生成 target action、entropy-regularized objective、target critics 与 Polyak update 均存在 |
| `rlpd` | B | offline pretrain、offline/online 混合 batch、高 UTD 存在；learner 直接继承 SAC，缺论文默认 ensemble/layer norm 等配方 |
| `crossq` | A | 无 target critics、current/next joint BatchNorm 和 delayed actor 接入 |
| `discrete_sac` | B | 离散期望式 actor/critic/entropy 更新存在；仍需论文协议和数值对齐 |
| `tqc` | B | quantile critics、quantile Huber 与 top-quantile truncation 存在；网络和训练协议仍为紧凑版 |
| `redq` | B | critic ensemble、随机子集 target 与高 UTD 存在；训练配方未 canonical 对齐 |
| `edac` | B | ensemble 与 action-gradient diversity penalty 存在；训练配方未 canonical 对齐 |
| `ddpg` | A | deterministic actor、critic、target networks 与软更新完整 |
| `naf` | A | 状态值、优势二次型和解析 greedy action 路径存在 |
| `d4pg` | B | distributional critic 存在；无分布式系统、n-step 和 PER |
| `drq` | B | random crop/shift augmentation 与 SAC 接入；像素协议和训练配方尚未 canonical 对齐 |
| `curl` | B | query/key contrastive representation loss 与 SAC 接入；未对齐完整论文训练协议 |
| `drqv2` | B | random shift + TD3-like update 存在；缺论文关键 n-step、探索调度等完整配方 |
| `td3` | A | clipped twin critics、target policy smoothing、delayed policy update 存在 |
| `td3_bc` | A | TD3 critic 与 Q-maximization + behavior-cloning actor objective 存在 |

### Offline

| 注册名 | 等级 | 代码审计结论 |
|---|---|---|
| `bc` | N | 合法行为克隆 baseline，但不是单一 RL 论文复现声明 |
| `decision_transformer` | B | RTG/state/action conditioning、causal Transformer、masked action MSE 存在；三模态被每步相加，而非论文的交错 token 序列（`src/axiomrl/models/decision_transformer.py:120-146`） |
| `bcq` | A | behavior VAE、候选动作采样、perturbation actor 与 clipped double Q 存在 |
| `bear` | B | behavior VAE 与 MMD support constraint 存在；使用固定 penalty，缺完整 dual/adaptive 约束配方 |
| `awac` | A | critic advantage 与指数优势加权行为回归存在 |
| `crr` | A | critic-regularized binary/exp weighted regression 存在 |
| `cal_ql` | B | return-to-go calibration 与 CQL penalty 存在；采样/Lagrange 等仍为简化实现 |
| `xql` | A | Gumbel-rescale value regression 与优势加权 actor 存在 |
| `iql` | A | expectile value regression、TD critic、指数优势加权 actor 存在 |
| `awr` | A | return/value advantage 与 capped exponential regression 存在 |
| `marwil` | A | moving advantage normalization 与指数加权 imitation objective 存在 |
| `cql` | B | continuous conservative logsumexp penalty 存在；动作采样、密度修正和 Lagrange 版本被简化 |
| `rebrac` | A | actor/critic 两侧 behavior regularization 接入 TD3-style learner |

### World-model / planning

| 注册名 | 等级 | 代码审计结论 |
|---|---|---|
| `dreamer` | C | 确定性 CNN+GRU、一步重建/奖励、REINFORCE actor；无随机 RSSM/KL/解析 dynamics gradients |
| `dreamerv3` | C | 在上述 Lite 基类上加局部稳定化项；无 DreamerV3 完整表示、预测目标和配方 |
| `diamond` | C | 小型去噪辅助模块；不是扩散环境模拟器，也不在扩散世界中完整训练策略 |
| `horizon_imagination` | C | 在 Lite DIAMOND 上调 horizon/权重；无论文的多未来并行去噪和解耦采样计划 |
| `po_dreamer` | C | 简单 memory fusion；无论文的随机双分支 state-space model |
| `twisted` | C | GRU 世界模型 + 像素 persistence；无 Transformer、3D 时空编码和图/最优传输解码 |
| `mow` | C | 单任务 GRU 世界模型上的小型 dense MoE；无模块化 VAE、混合 Transformer、多任务聚类 |
| `eadream` | C | 用像素/奖励阈值生成启发式标签；无 EAWM 的 automated event generator 和 Generic Event Segmentor；文档还把 Event-Aware 错写成 Energy-Aware |
| `muzero` | B | representation/dynamics/prediction、MCTS、自博弈 target 与 recurrent unroll 存在；PUCT 已使用 `reward + discount × child value`，但仍是缺少 support transform、min-max normalization 和 reanalysis 的紧凑标量版 |
| `gumbel_muzero` | C | 普通 MCTS 后做 Gumbel-max；无 Sequential Halving、无放回筛选、completed-Q policy improvement |
| `efficientzero` | C | 主要只增加 latent consistency；缺 value prefix、off-policy correction/reanalysis 等 EfficientZero 栈 |
| `scalezero` | C | MLP MuZero + dense MoE gate；无多任务 UniZero/Transformer、LoRA Dynamic Parameter Scaling |
| `mopo` | B | probabilistic ensemble、uncertainty penalty、offline synthetic rollout 与 SAC 混合存在；训练配方为紧凑版 |
| `mbpo` | B | ensemble、短 model rollout、real/model batch 混合与 SAC 存在；训练调度为紧凑版 |
| `pets` | A | probabilistic ensemble、particles 与 CEM planning 的核心闭环存在 |

### Goal-conditioned / contrib

| 注册名 | 等级 | 代码审计结论 |
|---|---|---|
| `her` | A | future goal relabel、desired-goal 替换和 reward recomputation 真正发生在 replay sample（`src/axiomrl/data/her_replay_buffer.py:180-204`） |
| `recurrent_ppo` | N | 合法 PPO+LSTM 扩展，但不是唯一 canonical 论文复现对象 |

## 新近世界模型的原始论文核对

这些名称在现有算法文档中最容易被错误描述，审计以原始来源为准：

- [Horizon Imagination](https://arxiv.org/abs/2602.08032)：核心是并行去噪多个未来观测，以及将 denoising budget 与有效 horizon 解耦的采样计划。
- [Mixture-of-World Models](https://arxiv.org/abs/2602.01270)：模块化 VAE、带任务条件专家和共享 backbone 的混合 Transformer、梯度任务聚类。
- [Event-Aware World Model](https://arxiv.org/abs/2601.19336)：自动事件生成器与 Generic Event Segmentor；不是 Energy-Aware Dreamer。
- [PO-Dreamer](https://openreview.net/pdf?id=QklhZ70C49)：memory-guided dual-branch state-space model。
- [TWISTED](https://openreview.net/forum?id=1O8Jye1P0k)：Transformer、3D spatio-temporal encoding、graph-based optimal-transport decoding。
- [ScaleZero](https://arxiv.org/abs/2509.07945)：多任务 UniZero/MoE 与基于 LoRA 的 Dynamic Parameter Scaling。

其余经典算法的原始论文链接已列在 `docs/algorithms/on-policy.md`、`off-policy.md`、`offline.md` 和 `model-based.md`；本审计使用论文定义，不使用文档中的稳定性宣传作为证据。

## 建议处理顺序

1. **先修命名和文档**：将 C 级实现显式改为 `*-lite` / `*-inspired`，或从公开算法清单移到 prototype；修正 EADream、动作空间和“分布式”描述。
2. **再补关键机制**：优先处理 Dreamer、Gumbel MuZero、Rainbow、Agent57、JOWA，因为它们当前名称与实现差距最大。
3. **最后做结果认证**：为每个准备宣称论文复现的算法固定论文版本、环境 wrapper、超参数、训练预算、作者代码基线和至少 3–5 seeds；只有达到预先定义的误差区间后再标记 certified。
