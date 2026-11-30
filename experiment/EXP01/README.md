# EXP01：霞鹜文楷，骨架条件像素空间 Flow Matching

使用物理 **GPU 2、3**，512×512 灰度，时间条件 U-Net，从零训练。
训练目标是 `MSE(v(x_t,c,t), x1-x0)`，其中 `x_t=(1-t)*x0+t*x1`。
骨架提取器只离线制作配对数据；生成模型和网页推理均不调用它。

## 启动

从项目根目录执行（也支持在其他目录用脚本绝对路径）：

```bash
# 项目现有 .venv 已安装并检查；新环境先安装项目依赖，再安装：
.venv/bin/python -m pip install -r experiment/EXP01/requirements.txt

# 推荐：独立于当前终端后台运行，输出 PID / PGID / 日志路径。
bash experiment/EXP01/start.sh

# 或在前台运行，供调试使用，勿与后台同时启动。
bash experiment/EXP01/run.sh
```

默认执行：检查 GPU → 下载并校验约 7.7 MB 冻结提取器 → 制作 8,502 对数据 →
200 步无权重保存的双卡预检 → 重新初始化并正式训练 100,000 步 → 最佳权重评测。
不下载 1.65 GB 提取器训练数据集，不重新训练提取器。

仅准备数据或仅跑预检：

```bash
bash experiment/EXP01/run.sh --prepare-only
bash experiment/EXP01/run.sh --preflight-only
```

所有启动方式共享 `run.lock`，拒绝重复运行。显卡被占用时退出，不结束其他任务。
预检 CUDA OOM 时依次尝试每卡 8/4/2/1 张，累积 1/2/4/8 次，始终有效 batch=16。
其他错误直接停止。正式训练失败不会自动重启或覆盖已有权重。

## 日志、数据与权重

- 日志目录固定为本目录 `/home/czy/CalliGen/experiment/EXP01/`。
- `console.log`：后台整个流水线输出；`training_process.json`：协调器 PID、进程组及启动命令。
- `preflight.jsonl`、`preflight_summary.json`：预检损失、显存和实测总耗时估计。
- `train.jsonl`、`status.json`：训练和完整验证记录、最近状态。
- `train_config.json`：实际配置、依赖版本、代码和数据哈希、GPU UUID。
- `train_summary.json`：训练完成状态、最佳验证指标和 checkpoint 哈希。
- `data_qc.png`、`data_report.json`：30 个训练字的目标、热图、阈值结果、最终条件检查。
- `data_integrity_audit.json`：全部17,004张实际图片的哈希、非空、尺寸和边距检查，以及字体和提取器哈希。
- `evaluation.json`、`test_metrics.csv`、`loss_curves.svg/png`、`results/`：测试和采样步数评测、延迟、最终示例。
- `pipeline.json`、`failures/`：流水线状态和失败原因。

数据根目录（可在 `config.json` 中调整，但必须位于 `/data`）：

```text
/data/CalliGen_czy/experiments/wenkai_cfm_pixel_unet_s42_v1/
  pretrained/centerline-extractor-v2.pt  # 固定来源的离线提取器资产
  data/manifest.json                   # 字符隔离的配对数据及图像哈希
  cache/                               # 下载和依赖缓存
  checkpoints/best.pt                  # 本实验唯一训练权重
```

每 1,000 步及最后一步，用 EMA、固定逐样本噪声、Euler 32 步，完整评估 425 对验证数据。
按生成图 `[0,1]` L1 严格择优，原子替换唯一的 `best.pt`，并报告 SSIM、前景 IoU、白图/骨架基线。
不保存原始模型副本、优化器、判别器、latest、final 或历史轮次权重。
因此中断后不能精确续训，启动时检测到已有 `best.pt` 会退出保护它；新实验应换目录。

查看状态：

```bash
tail -f experiment/EXP01/console.log
cat experiment/EXP01/status.json
cat experiment/EXP01/preflight_summary.json
nvidia-smi -i 2,3
```

需要手动停止时，核对 `training_process.json` 的 PID/PGID 属于本实验后，对该进程组发 SIGTERM。
不要仅结束协调器，以免遗留 DDP 子进程。

## 训练配置与数据边界

默认固定配置见 `config.json`：100,000 次优化器更新、全局 batch16、BF16、AdamW(0.9,0.999)、
weight decay0.01、warmup2,000 步至1e-4、余弦降至1e-5、梯度裁剪1、EMA0.999、seed42。
无时长上限和提前停止；所有预检结束后从零正式训练。

U-Net 的输入为噪声状态与骨架拼接的两个通道，输出一个通道的无界速度。
通道64/128/256/384/512，注意力仅在32×32与中间层，时间输入为连续浮点 `1000*t`。

字体固定 WenKai Regular v1.530；提取器固定 revision
`2477f2ea7d5a174b78ff3c96181ac68b5c0b7ecd`，权重下载后严格校验 SHA256。
单字在256×256进冻结提取器，采用官方阈值0.65，随后与目标使用相同排版变换。
多字缩小时用保留前景的 BOX 缩放，避免细线恰好落在采样像素之间而消失，最后细化并统一为3像素线宽。
目标字图在512×512画布上保留至少48像素外边距。骨架的3像素膨胀会向外扩展1像素：
本次全量审计中，65/8,502张骨架的最小边距为47像素，其余至少48像素；所有图片均远离画布边界。
实际测量与文件哈希见 `data_integrity_audit.json`。此处区分渲染边距与膨胀后的边距，训练数据保持原有版本。
3,502个单字+5,000个多字，训练/验证/测试为7651/425/426，各集合字符互不重叠。
缓存包含提取器版本、阈值、渲染和缩放规则，复用时核对每张图像 SHA256。

质量目标：测试 L1≤0.02、SSIM≥0.95、前景 IoU≥0.85 且超过基线。
这是实验目标，评测如实记录 `quality_pass`，不会因训练完成便声称达到目标。
测试集仅在模型选择结束后评测；8/16/32/64步比较使用验证集，正式默认仍固定32步。

## 生成与前端

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 .venv/bin/python \
  experiment/EXP01/infer.py inference_skeleton/永.jpg experiment/EXP01/results/永_manual.png

# 使用同一份 best.pt 启动现有前端和 API，默认 http://127.0.0.1:8001
bash experiment/EXP01/serve.sh
```

项目的 `ModelRunner` 已支持按 checkpoint 的 `model_type` 加载 FM，并保留旧 GAN 加载方式。
`/api/health` 返回实际 checkpoint 哈希、模型类型及采样配置。
前端未构建时在 `web/frontend` 执行 `npm run build`。单次生成默认固定 seed42、Euler32步。
权重尚不存在时推理和网页会明确报错，不用旧权重或渲染字体替代模型生成。

训练和最终评测结束后，可执行完整的真实浏览器验收（临时服务只使用物理 GPU2，结束后停止）：

```bash
.venv/bin/python experiment/EXP01/audit_demo.py --start-server
```

该检查核对训练、评测、API、浏览器使用同一权重 SHA256，验证固定种子可复现、
修改骨架会改变输出，并实际完成示例生成、手绘生成和 PNG 下载。
结果写入 `demo_audit.json` 与 `demo/`；人工对比 `demo/condition_response.png`。

也可在后台训练已启动后启动本实验的自动收尾进程：

```bash
.venv/bin/python experiment/EXP01/finalize.py --background
```

它观察同一协调器 PID 和启动时间，等待其真实退出，再核对全量训练、验证择优、唯一权重、
测试覆盖和哈希，执行浏览器验收。记录写入 `finalizer.log`、`finalizer_status.json` 和
`completion_audit.json`，不会因日志暂时没有更新而重启训练。

CPU 检查（不启动训练、不下载权重）：

```bash
.venv/bin/python experiment/EXP01/test_exp01.py
```
