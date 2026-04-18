# KOH2026 训练说明

本目录是 KOH 2v2 强化学习对抗题的本地训练工作区。

当前内容包含：
- baseline 训练代码（DQN）
- Rainbow-lite 改进训练器（保持提交结构兼容）
- 地图增强脚本
- 交叉训练脚本
- 训练策略文档

## 1. 目录结构

- `KOH_rules.md`：官方规则
- `koh_baseline_template.py`：基线 DQN 训练器
- `koh_rainbow_selfplay.py`：Rainbow-lite + 对手池交叉训练
- `augment_maps.py`：地图几何增强（旋转/翻转/转置）
- `train_recipe.sh`：基线阶段化训练命令
- `train_crossplay_cycle.sh`：交叉训练命令
- `KOH_training_strategy.md`：策略说明
- `map/`：原始地图（当前 3 张）

## 2. 算法与框架

### 2.1 框架

- PyTorch
- safetensors

### 2.2 当前推荐算法

在比赛固定提交结构约束下，优先使用 Rainbow-lite DQN：

- Double DQN
- Prioritized Replay (PER)
- N-step return
- action mask 感知的采样与贪心选择
- opponent pool（scripted + 冻结 checkpoint）交叉训练

训练稳定性备注（已在代码默认参数中启用）：

- 更慢的 epsilon 衰减（避免很快锁死在坏策略）
- 默认不做 reward clip（保留终局胜负信号）
- 更强的目标导向奖励塑形（降低长期全负回报）

说明：
- 没有使用会改变提交结构的 Dueling/C51/NoisyNet 头。
- 提交仍需匹配官方固定结构（77 -> 256 -> 256 -> 18）。

## 3. 环境准备

### 3.1 必要文件

`koh_env.py` 是比赛平台下发的官方环境文件，本仓库不会自动生成它。

你必须先从平台下载 `koh_env.py`，并放到当前目录（与 `koh_baseline_template.py` 同级），否则训练器会报错：

`ModuleNotFoundError: No module named 'koh_env'`

可先自检：

```bash
cd /Users/playbi/code/py_learn/ctf_2026/KOH2026
ls -l koh_env.py
```

### 3.2 Python 依赖

建议使用项目虚拟环境（示例路径 `.venv`）：

```bash
/Users/playbi/code/py_learn/.venv/bin/python -m pip install numpy torch safetensors
```

## 4. 快速可行性测试

### 4.1 地图增强测试

```bash
cd /Users/playbi/code/py_learn/ctf_2026/KOH2026
/Users/playbi/code/py_learn/.venv/bin/python augment_maps.py --input-dir map --output-dir map_aug_smoke
```

### 4.2 单回合训练烟雾测试

先确认 `koh_env.py` 已放好，再运行：

```bash
cd /Users/playbi/code/py_learn/ctf_2026/KOH2026
/Users/playbi/code/py_learn/.venv/bin/python koh_rainbow_selfplay.py --role attack --maps-dir map_aug_smoke --episodes 1 --seed 0 --output runs/smoke_attack.safetensors
```

## 5. 训练方式

### 5.1 基线流程（简单）

```bash
cd /Users/playbi/code/py_learn/ctf_2026/KOH2026
bash train_recipe.sh
```

### 5.2 交叉训练（推荐）

默认 3 个 cycle，可传入 cycle 数量：

```bash
cd /Users/playbi/code/py_learn/ctf_2026/KOH2026
bash train_crossplay_cycle.sh 3
```

脚本支持多线程采样，默认 `NUM_WORKERS=4`。你可以覆盖：

```bash
NUM_WORKERS=8 bash train_crossplay_cycle.sh 3
```

如果你要固定解释器（避免系统 Python 与虚拟环境错位），可一起传：

```bash
PYTHON_BIN=/Users/playbi/code/py_learn/.venv/bin/python NUM_WORKERS=8 bash train_crossplay_cycle.sh 3
```

也可以直接调用训练器：

```bash
/Users/playbi/code/py_learn/.venv/bin/python koh_rainbow_selfplay.py --role attack --maps-dir map_aug --episodes 12000 --num-workers 8 --output runs/attack_mt.safetensors
```

输出目录：
- 中间池：`runs/pool_attack/`、`runs/pool_defense/`
- 最终候选：`runs/final/attack_final.safetensors`、`runs/final/defense_final.safetensors`

## 5.3 自动化脚本（拉对局数据 -> 训练 -> 上传）

脚本：`koh_autopipeline.py`

它会按顺序执行：

1. 登录平台
2. 拉取当前回合地图与对局数据（可选回放）
3. 调用 `train_crossplay_cycle.sh` 训练
4. 自动上传 `attack_final.safetensors` 与 `defense_final.safetensors`

先设置账号环境变量：

```bash
export KOH_USERNAME="你的账号"
export KOH_PASSWORD="你的密码"
```

单次执行：

```bash
cd /Users/playbi/code/py_learn/ctf_2026/KOH2026
/Users/playbi/code/py_learn/.venv/bin/python koh_autopipeline.py --python-bin /Users/playbi/code/py_learn/.venv/bin/python --num-workers 8 --cycles 1
```

循环执行（例如每 30 分钟一次）：

```bash
/Users/playbi/code/py_learn/.venv/bin/python koh_autopipeline.py --python-bin /Users/playbi/code/py_learn/.venv/bin/python --num-workers 8 --cycles 1 --loop-minutes 30
```

常用开关：

- 只抓数据不训练不上传：`--no-train --no-upload`
- 训练但不上传：`--no-upload`
- 不抓回放：`--no-fetch-replays`
- 指定回合：`--round-id <id>`

说明：请仅在比赛规则允许的范围内使用自动化功能。

## 5.4 每图专家 + Rainbow 融合训练

脚本：`koh_rainbow_specialist_pipeline.py`

思路：

1. 先对每张地图分别训练专家模型（attack/defense）
2. 对专家权重做 model soup（参数均值）得到单模型初始化
3. 在全图增强池中做 Rainbow 交叉微调，输出最终单提交模型

示例：

```bash
cd /Users/playbi/code/py_learn/ctf_2026/KOH2026
/Users/playbi/code/py_learn/.venv/bin/python koh_rainbow_specialist_pipeline.py --python-bin /Users/playbi/code/py_learn/.venv/bin/python --maps-dir map --aug-maps-dir map_aug --num-workers 8 --specialist-episodes 2500 --unified-episodes 8000 --cycles 2
```

输出：

- `runs/final/attack_final.safetensors`
- `runs/final/defense_final.safetensors`

## 6. 常见问题

### 6.1 报错 `No module named 'koh_env'`

原因：缺少官方环境文件。

处理：
- 把 `koh_env.py` 放到当前目录。

### 6.2 报错 `No module named 'numpy'`（或 torch/safetensors）

原因：运行解释器与安装依赖的解释器不一致。

处理：
- 使用同一个 Python 执行安装与训练，建议统一用 `.venv/bin/python`。

## 7. 提交前建议

1. 不要直接提交最后一个 checkpoint，先做离线对战选最稳模型。
2. attack 与 defense 分别挑选最优权重。
3. 确认权重文件能被固定结构网络加载。
