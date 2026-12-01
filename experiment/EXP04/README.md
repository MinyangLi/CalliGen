# EXP04：三字体条件 Student 与 MOPD

同一骨架选择文楷、行书、草书，输出保留主要字形与布局并切换笔法。
一个共享像素空间 Flow Matching U-Net，增加 3×256 字体 embedding。
固定映射 wenkai=0、xingshu=1、caoshu=2；推理仍为 512 灰度、Euler32。
本实验验证能力融合，不进行少步蒸馏，也不保证楷书骨架会自动转换为草书字形。

## 运行

```bash
.venv/bin/python -m pytest tests experiment/EXP04 -q
bash experiment/EXP04/start.sh
tail -f experiment/EXP04/console.log
cat experiment/EXP04/pipeline.json
.venv/bin/python experiment/EXP04/stop.py
```

按用户追加授权，指定物理 GPU0、1、2、3，使用现有 .venv，不安装或升级依赖。运行锁防止重复启动；
显卡占用时退出，不换卡或结束其他任务。训练进程后台独立运行。

流程：源文件/图片/教师审计 → 三乘三跨字体教师面板审阅 → 每模式30步无保存预检 →
共享FM预热2000步 → joint/offline/mopd各3000步 → 完整验证/测试 → 对照曲线、完整性审计与浏览器验收。
四卡每卡microbatch2、每字体累积1次；预检OOM仅允许microbatch2降至1、累积1增至2。
有效batch始终为每字体8、每轮24，与原两卡计划一致。
非OOM错误停止。固定预算跑满，不自动延长或重启。

教师为 EXP02 consistency 文楷与 EXP03 的行书/草书 best.pt，固定文件SHA256见 config.json。
文楷来源实验曾被用户停止，本轮使用实际保存的第2000步最佳EMA，不视为完整训练的终点。
现有教师未全部达到旧绝对质量目标，报告分别给出教师能力保留和绝对质量。

### 教师审阅

`teacher_baseline.json` 包含每教师425条验证样本与每来源30条骨架×三字体的270张输出。
九张面板在 `teacher_val_panels/`。流水线在 `awaiting_teacher_review` 等待实际视觉检查。
检查所有面板的主笔画、布局、起收笔与字体差异，拒绝系统性空白、结构破坏或风格失效。
执行实验的代理查看图片后，在 `teacher_review.json` 记录：

```json
{
  "baseline_sha256": "当前teacher_baseline.json的SHA256",
  "passed": true,
  "reviewed_panels": {"面板绝对路径": "面板SHA256"},
  "observations": ["实际观察结论与局限"]
}
```

必须覆盖baseline中的所有面板；自动非空检查不能代替视觉审阅。
独立执行 `.venv/bin/python experiment/EXP04/audit.py --data-only` 可只做数据审计。

## 数据与三组对照

复用三套只读manifest，限定共有3500字，保留原字符分组。
文楷训练7638条，行书/草书各7649条；每字体验证425、测试426条。
验证和测试字符不得出现在任何字体的训练集。

共用文楷骨干初始化，新增embedding清零。预热只使用真实匹配对，选择最佳EMA；
三组从同一预热权重启动，重置优化器与独立随机流。

|组|目标|蒸馏状态|
|---|---|---|
|joint|真实配对FM|无|
|offline|FM + KD|真实来源字图与噪声插值|
|mopd|FM + KD|当前student自己的Euler32轨迹|

FM anchor每字体8条真实匹配对。B/C另外每字体8条蒸馏输入，来源为4条本字体、另两字体各2条。
跨字体输入仅以目标字体teacher的速度为监督，来源字图只构造offline状态，不能当目标字体真值。
同一批数据与FM/KD噪声使用按step/style/rank派生的独立随机流，使B/C条件与时间一致。
本轮不启用随机几何增强，避免不同组的数据读取顺序改变增强结果。

MOPD每次更新使用当前student重新rollout；teacher冻结，在相同状态/时间/骨架上查询。
32个起点分为四段，每段均匀取一点，K4损失平均。状态detach后重算student梯度；
不保存32步计算图，不跨更新复用轨迹，不用EMA生成训练轨迹。
采用velocity MSE，即Euler转移MSE除以固定步长平方；不将确定性路径损失称为有限KL。
三字体等权，全部累积后optimizer更新一次。

AdamW(0.9,0.999)、weight decay0.01、BF16、clip1、EMA0.999。
每阶段前200步LR预热至2e-5，余弦到2e-6；B/C的KD权重前300步0→1。
初始状态和每500步完整验证，以最差字体L1/teacher L1择优，平局比较平均比值。
测试集只在全部训练组模型选择结束后使用。

## 产物与限制

权重与teacher图像缓存位于 `/data/CalliGen_czy/experiments/exp04_mopd_s42_v1/`。
warmup/joint/offline/mopd各只保存 `checkpoints/best.pt`，不保存optimizer或历史权重；
不能精确续训，已存在权重时拒绝启动覆盖。旧实验和教师文件只读。

日志、状态、对照图与报告在本目录：

- `pipeline.json` / `process.json` / `console.log`：整个流水线。
- `teacher_baseline.json` / `data_report.json`：教师验证、跨来源图与数据来源。
- 每组 `train.jsonl` / `train_summary.json` / `evaluation.json`：损失、预算、逐字体指标与延迟。
- `cost_estimate.json`：由预检测量的耗时估算，不含完整验证开销。
- `completion_audit.json` / `comparison_curves.png`：组间差异与完整性审计。
- `mopd/demo_audit.json`：真实HTTP/浏览器/下载与单checkpoint加载验证。

各字体能力保留门槛：L1≤teacher×1.05，SSIM下降≤.005，IoU下降≤.02，骨架F1下降≤.01。
同骨架、同噪声切字体，输出到三teacher参考的前景距离/混淆矩阵仅为诊断，不是独立风格分类器。
最终样张仍需视觉审阅；自动完成不代表视觉质量通过，也不自动替换现有生产服务。
这是单seed首轮；B/C等更新与监督数量，MOPD增加rollout成本，单独报告GPU-hours与模型调用数量。

## 单模型推理与网页

```bash
.venv/bin/python experiment/EXP04/infer.py inference_skeleton/永.jpg /tmp/永_草书.png --style caoshu --device cpu
bash experiment/EXP04/serve.sh
```

默认 `http://127.0.0.1:8004/calligen`，GPU0，加载mopd最佳student。
可设 `EXP04_ARM=joint` 或 `offline` 查看对照，`EXP04_DEVICE=cpu` 切CPU。
服务只加载一个student，字体选择传入class_labels，不切换checkpoint，不加载三个teacher或HF提取器。
GET /api/styles列三字体，POST /api/generate-font沿用image/style/mode，响应增加实际style。
前端结果标签与下载文件名属于实际生成请求，切换选项不会重命名已有结果。

## 方法出处

参考 [DiffusionOPD](https://github.com/ali-vilab/DiffusionOPD)，固定commit
`0c85bf0193a6da24bb1f72152b612d353a154999`，Apache-2.0；
[论文](https://arxiv.org/abs/2605.15055)。采用其student轨迹、对应教师监督和全任务累积的训练结构，
数学与实现适配本项目时间从0到1的像素Flow Matching，不下载SD3或原库任务奖励模型。
当前实现为本项目独立代码，未复制上游源文件。
