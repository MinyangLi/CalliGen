# EXP02：冻结 HF 骨架提取器的往返一致性

依据 `assets/CalliGen_Proposal_8_Slides.pptx` 第7页。
单字体霞鹜文楷、512灰度、物理GPU2和3；复用EXP01配对数据，字符隔离不变。

## 两组与梯度

两组从EXP01第29,000步EMA权重初始化，各最多微调5,000步：

- control：普通Flow Matching。
- consistency：FM加冻结HF提取器的骨架往返一致性。

每个优化器更新共享同一批数据、几何增强、噪声与时间；两组独立参数、AdamW状态和EMA。
同一双卡DDP进程内依次更新两组，释放计算图后再更新另一组，避免两套激活同时占用显存。
两组实际步数始终相同，普通微调控制组用于区分“继续训练”和新增损失的影响。

`xhat1 = xt + (1-t)*v(xt,c,t)`，不在每个训练batch展开32步ODE。
只对`t>=0.5`样本计算结构项，但分母为原始microbatch大小；DDP与累积保持全局masked mean。
字图转墨迹强度[0,1]，可微缩小到256，送入原始HF提取器得到sigmoid热图。
提取器参数`requires_grad=False`、`eval`，**不能对生成分支使用no_grad、detach或硬阈值**。
输入骨架用最大池化缩小到256。两者用3x3最大池化构造±1像素邻域，计算soft precision/recall的F1。
一致性损失为`1-F1`，权重前1,000步线性0→0.01；FM主损失与速度输出不变。

已有CPU诊断：真实目标字图的HF骨架容差F1约0.996（单字）和0.999（多字），
直接soft Dice约0.53，故允许细线宽度及栅格化差异，不强制逐像素相同。

## 启动与状态

使用项目现有`.venv`，不重新安装或升级依赖。从项目根目录：

```bash
.venv/bin/python -m pytest experiment/EXP02/test_exp02.py -q
bash experiment/EXP02/start.sh
# 或前台（不要与后台并行）：
bash experiment/EXP02/run.sh
tail -f experiment/EXP02/console.log
cat experiment/EXP02/status.json
```

启动执行：只读来源/17,004张图片哈希检查→GPU映射与空闲检查→200步双组无保存预检→
从初始权重重建两组与优化器正式微调→最终两组测试→真实浏览器→完整审计。
预检仅CUDA OOM时依次每卡8/4/2/1，累积1/2/4/8，有效batch每组16。
其他错误退出；已有本实验权重时拒绝重启覆盖，运行锁阻止重复启动。

学习率2e-5、预热200步、余弦降至2e-6；AdamW、BF16、EMA0.999、clip1沿用EXP01。
每1,000步用固定逐样本噪声、Euler32完整验证425条。
初始模型参与最佳模型选择，避免微调退化覆盖更好的初始结果。
两组均连续3轮无有效改善时同步早停；有效改善为L1累计降低至少0.5%，或独立骨架F1增加至少0.001。
最佳checkpoint仍按严格最低L1保存，与早停阈值分开。

## 位置与保护

所有脚本、日志、状态、图片、CSV及审计均在本目录。

```text
/data/CalliGen_czy/experiments/wenkai_cfm_consistency_s42_v1/
  control/checkpoints/best.pt
  consistency/checkpoints/best.pt
  cache/
```

每组只有一个最佳推理EMA权重，原子替换；不保存optimizer、原始模型、提取器副本、latest/final或历史权重。
EXP01所有文件只读；输出根目录与其重合、包含或被包含均报错。
初始权重SHA256固定为`12ec8deba5f069b79e4d55690d8ca2d0e9a281b37120836bb134d07a319f1894`。
启动、训练结束及最终审计均校验初始权重、冻结提取器和数据manifest；最终重查所有图片哈希。
不保存优化器意味着不能精确续训；不会自动重新开始一个已保存权重的运行。

## 评测与前端

选择结束后，两组各完整评测425条验证、426条测试。
记录图像L1/SSIM/笔画IoU，以及独立于HF的硬骨架F1（512下±2像素）。
报告单字/多字分项、B减A差值、10个手绘例子和延迟；不会预设新增损失一定有效。
比较图`results/comparison.png`依次为输入、control、consistency。

```bash
# 默认一致性组；可设置 EXP02_ARM=control 查看对照组
bash experiment/EXP02/serve.sh
# 默认 localhost:8001；用 EXP02_PORT 修改端口
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 .venv/bin/python \
  experiment/EXP02/infer.py inference_skeleton/永.jpg experiment/EXP02/results/永_manual.png
```

模型类型/推理协议不变，前端只运行生成器，不加载提取器。
自动浏览器验收临时服务只用GPU2；核对权重hash、实际生成/手绘/下载、固定种子复现和修改骨架响应，结束后停止服务。
`completion_audit.json`自动检查完成后仍标记人工图片审阅待完成，不能将自动通过等同于视觉质量已通过。
