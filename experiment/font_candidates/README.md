# 后续单字体训练候选

来源：Google Fonts，固定提交 `5026800714d07231937d92eb4cceabf06e05d74e`。两款字体本体许可均为 SIL OFL 1.1；各目录保留完整 OFL.txt。

| 风格 | 字体 | 文件 | 当前字表覆盖 |
| --- | --- | --- | --- |
| 行书 | Zhi Mang Xing | `/data/CalliGen_czy/fonts/ZhiMangXing/ZhiMangXing-Regular.ttf` | 3500/3502 |
| 草书 | Liu Jian Mao Cao | `/data/CalliGen_czy/fonts/LiuJianMaoCao/LiuJianMaoCao-Regular.ttf` | 3500/3502 |

三款字体共同覆盖 3500/3502 字，见 `common_characters.json`。
样张见 `font_comparison.png`；精确版本、SHA256、来源与缺字明细见 `coverage_report.json` 和字体目录中的 `SOURCE.json`。

本次只准备字体资产、覆盖报告和样张，没有使用GPU或启动训练。
缺字不会回退到其他字体，以免污染目标字体；后续可采用共同覆盖字表做公平对照。
现有EXP01的字体哈希与覆盖检查固定为文楷；新字体需要独立实验配置和数据根目录。
行书、草书的连笔与省笔需要在后续制作数据时重新检查骨架质量。
