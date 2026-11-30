# CalliGen — 手绘骨架生成中文字体笔画

本机配置使用两张 A800 80GB、512×512 图像和 BF16 DDP，训练“霞鹜文楷”一种风格。React 画板通过本机 FastAPI 服务调用真实生成器，支持示例载入、手绘、结果预览和 PNG 下载。

## 目录与环境

代码和 Python 环境位于 `/home/czy/CalliGen`，字体、训练数据、日志与生成结果位于 `/data/CalliGen_czy`。
唯一训练权重为 `/data/CalliGen_czy/checkpoints/best.pt`。

在仓库根目录安装独立环境：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r requirements.txt
```

这是本机已验证的 CUDA 依赖组合；其他机器请参照 [PyTorch 官方版本说明](https://pytorch.org/get-started/previous-versions/)。`requirements_full.txt` 是原项目环境导出，不用于本机安装。

## 准备数据与双卡训练

```bash
.venv/bin/python prepare_data.py --root /data/CalliGen_czy --workers 8
python3 scripts/start_training.py --max_steps 30000 --max_seconds 9000 --patience 8
python3 scripts/status_local.py
```

数据程序下载固定版本 `v1.530` 的 [霞鹜文楷 Regular](https://github.com/lxgw/LxgwWenKai/releases/tag/v1.530)，保留 OFL 许可证并记录字体 SHA256。固定随机种子 42，先按字符分割，再生成单字和多字样本；训练、验证和测试集字符不重叠。本机生成 7,651 / 425 / 426 对图像，共 8,502 对。

默认使用物理 GPU `4,5`，每卡 batch 8、4 个加载进程。启动前检查占用，并用文件锁避免重复训练。需要换卡时，在启动前设置 `CALLIGEN_GPUS=0,1`；始终只允许两张不同的卡。启动脚本返回 PID，训练在终端断开后继续，状态和标准输出写入 data 盘的 `logs/`。

模型沿用 ResNet-9 生成器和 PatchGAN，使用 LSGAN + L1。本机配置关闭可选 LPIPS；手动启用时，预训练权重缓存在 `TORCH_HOME`。训练达到步数、时间上限，或连续 8 轮验证无改善后结束。

### 只保存最优推理权重

每轮计算完整验证集的平均重建 L1 loss，仅在严格改善时原子覆盖同一个 `best.pt`。其中只有生成器参数、结构、预处理配置、风格及最优指标，不包含判别器或优化器，不生成历史 checkpoint 或另一份 final 权重。

已有 `best.pt` 时，新的训练会保护原文件。需要继续改善时显式从它加载生成器，使用新初始化的判别器和优化器；这属于 warm start：

```bash
python3 scripts/start_training.py \
  --init /data/CalliGen_czy/checkpoints/best.pt \
  --max_steps 30000 --max_seconds 9000 --patience 8
```

双卡短测不保存任何权重：

```bash
bash scripts/train_local.sh --no-save --max_steps 4 --eval_batches 1 --max_seconds 300 --log_freq 1
```

原有单卡 `train_eval.py --real_dir ... --sk_dir ...` 入口仍可使用；两种旧骨架文件命名均被接受。原 `--ckpt_freq`、`--sample_freq` 和 `--inference_dir` 参数仅保留命令兼容性，当前均使用每轮验证与唯一最优权重策略。

## 启动前端演示

先构建前端，再从仓库根目录启动服务：

```bash
cd web/frontend
npm ci
npm run build
cd ../..
python3 scripts/start_demo.py
```

默认加载 data 盘的 `best.pt`，使用 GPU 4 推理，监听 `127.0.0.1:8000`。训练期间可用 `python3 scripts/start_demo.py --cpu`；训练结束后可用 `python3 scripts/start_demo.py --restart` 加载最终权重并切换到 GPU。重复启动不会创建第二个本项目服务。

在自己的电脑上转发端口，将服务器地址替换为你实际 SSH 使用的地址：

```bash
ssh -N -L 8000:127.0.0.1:8000 czy@服务器地址
```

打开 **http://localhost:8000/calligen**，载入“永 / 水 / 书法”或手绘笔画，点击 **Generate Fonts**，再点击 **Download** 保存结果。前端只展示已经训练好的风格。

服务接口：`GET /api/health`、`GET /api/styles` 和 `POST /api/generate-font`。生成请求为 `{image: PNG/JPEG/WebP data URL, style: "wenkai", mode: "drawing" 或 "template"}`，响应中的 `generatedImageUrl` 为 PNG data URL；每次请求不产生临时图片文件。

## 推理、评估与验收

CLI 与 HTTP 使用同一套白底处理、等比缩放、骨架化、3 像素膨胀及归一化逻辑：

```bash
.venv/bin/python inference_pix2pix.py \
  --ckpt /data/CalliGen_czy/checkpoints/best.pt \
  --input inference_skeleton/永.jpg \
  --out /data/CalliGen_czy/outputs/永.png --device cpu
.venv/bin/python evaluate.py --device cpu
```

评估遍历完整测试集，记录 L1、SSIM、笔画前景 IoU，以及纯白输出和原骨架基线。结果在 `logs/evaluation.json`；最终“永 / 水 / 书法”与对照图在 `outputs/`。模型从骨架恢复所学字体的笔画形态，输入字形结构会保留；测试集指标反映字体生成数据上的表现，手绘效果应结合实际示例查看。

可选开发与浏览器验收依赖安装在项目环境中：

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m playwright install chromium
python3 scripts/prepare_browser.py
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/check_demo.py
```

`prepare_browser.py` 只为本机 Ubuntu 24.04 下载并解压所需动态库到 `.browser-libs/`。Playwright 浏览器本体默认位于 `~/.cache/ms-playwright/`。浏览器验收连接真实模型服务，检查示例、鼠标绘制、生成图和下载，保存 `logs/browser_check.json` 和 `outputs/demo.png`。
