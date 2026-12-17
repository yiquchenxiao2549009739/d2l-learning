# 第 14 章 · 自然语言处理预训练实验记录

[本地看图页](index.html) · [本章讲义](../../docs/ch14/) · [程序](../../lessons/ch14/) · [随堂练习](../../exercises/ch14/) · [全书进度](../../progress.md)

## 从同一个词开始

先看 [14.8 的两句话](index.html#s8)，找到 bank 左右的不同之处。切到对照，观察当网络不能读取这些差异时，两份 bank 向量会怎样变化。把结果与 [14.7 的静态词表](index.html#s7) 对比，再到 14.9、14.10 看模型怎么获得训练信号。

在项目根目录的 PowerShell 中先执行前两行，观察图后再执行第三行。14.8 可直接运行，无需准备数据。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch14/08_bert.py --guided
& $py lessons/ch14/08_bert.py --context 0
```

交互终端会尝试打开本次结果。普通运行只更新 `artifacts/ch14/` 中该节的图和 JSON。加 `--no-open` 可以只存图，加 `--cpu` 可指定 CPU。页面上“默认”和“对照”显示讲义的两次存档，滑块读取存档或按公式计算。浏览器内拖动滑块不会重新训练。

## 对照记录

| 讲义 | 参数与改动 | 观察结果 | 图与数据 |
| --- | --- | --- | --- |
| [14.1 词嵌入](../../docs/ch14/01_word2vec.md) | `--cbow` 0 → 1 | 手设两张二维表。like 预测两侧时，cats 和 milk 各占 43.69%。反向用两侧平均向量猜中间，like 得到 70.21%。两次预测的目标个数不同。 | [默认图](figures/14_1.png) · [改参图](figures/14_1_compare.png) · [读数](14_1_metrics.json) · [改参读数](14_1_compare_metrics.json) |
| [14.2 近似训练](../../docs/ch14/02_sampling.md) | `--negatives` 2 → 1 | 固定 like 的三个分数为 2、−2、0。负采样损失 0.9470。少抽得分为 0 的 rails 后为 0.2539，恰好相差 ln(2)。 | [默认图](figures/14_2.png) · [改参图](figures/14_2_compare.png) · [读数](14_2_metrics.json) · [改参读数](14_2_compare_metrics.json) |
| [14.3 构造词对](../../docs/ch14/03_ptb.md) | `--window` 2 → 1 | PTB 下采样后取五个词演示。半径 2 有 14 对正例、56 对负例、30 个填充。半径 1 分别为 8、32、10。 | [默认图](figures/14_3.png) · [改参图](figures/14_3_compare.png) · [读数](14_3_metrics.json) · [改参读数](14_3_compare_metrics.json) |
| [14.4 训练词向量](../../docs/ch14/04_skipgram.md) | `--epochs` 8 → 1 | 训练与验证各 79105、5322 个中心词位置。验证损失从第 1 轮 0.493 升到第 8 轮 0.733，同期训练从 0.442 降至 0.268。验证指标按固定词对计算。 | [默认图](figures/14_4.png) · [改参图](figures/14_4_compare.png) · [读数](14_4_metrics.json) · [改参读数](14_4_compare_metrics.json) |
| [14.5 GloVe](../../docs/ch14/05_glove.md) | `--count` 8 → 2 | 手设 3 × 4 次数表，拟合 10 个非零格。ice 与 solid 的目标从 ln(8) 变为 ln(2)，两次训练后最大绝对误差均小于 0.000001。 | [默认图](figures/14_5.png) · [改参图](figures/14_5_compare.png) · [读数](14_5_metrics.json) · [改参读数](14_5_compare_metrics.json) |
| [14.6 子词嵌入](../../docs/ch14/06_subword.md) | `--merges` 6 → 2 | 小词表按频数学习合并。六条规则将 replaying 切成 4 段，两条切成 7 段。9 个带边界的三元组都见过。片段向量只用来核对加法。 | [默认图](figures/14_6.png) · [改参图](figures/14_6_compare.png) · [读数](14_6_metrics.json) · [改参读数](14_6_compare_metrics.json) |
| [14.7 相似性与类比](../../docs/ch14/07_analogy.md) | `--japan` 0 → 1 | 真实 GloVe 词表有 400000 行、50 列。italy 的最近邻为 spain，加入 paris−france 的方向后首位为 rome。改查 japan 得到 japanese 和 tokyo。 | [默认图](figures/14_7.png) · [改参图](figures/14_7_compare.png) · [读数](14_7_metrics.json) · [改参读数](14_7_compare_metrics.json) |
| [14.8 理解 BERT](../../docs/ch14/08_bert.md) | `--context` 1 → 0 | 两个句子中 bank 同位置。查表距离为 0，两层随机初始化编码后约 0.9587。每层都屏蔽两处不同的词后距离为 0。这里只验证上下文能影响表示。 | [默认图](figures/14_8.png) · [改参图](figures/14_8_compare.png) · [读数](14_8_metrics.json) · [改参读数](14_8_compare_metrics.json) |
| [14.9 构造 BERT 样本](../../docs/ch14/09_wiki.md) | `--percent` 15 → 30 | WikiText-2 的同一相邻句对。15% 选中下标 2、9，30% 选中 2、3、9。后者的第 3 号位置保留原词，两次均出现两个遮盖标记。 | [默认图](figures/14_9.png) · [改参图](figures/14_9_compare.png) · [读数](14_9_metrics.json) · [改参读数](14_9_compare_metrics.json) |
| [14.10 预训练 BERT](../../docs/ch14/10_pretrain.md) | `--steps` 240 → 20 | 微型 BERT 验证 MLM 交叉熵在第 20、240 步分别为 7.052、6.420，NSP 为 0.735、0.694。末步猜对 193/1928 个词，下一句判断答对 256/512。 | [默认图](figures/14_10.png) · [改参图](figures/14_10_compare.png) · [读数](14_10_metrics.json) · [改参读数](14_10_compare_metrics.json) |

## 新机器怎样准备

阅读 PDF 和本地页面无需原始语料。14.1、14.2、14.5、14.6、14.8 以及十道练习也无需下载。程序复用 openmmlab 的 Python 3.8.20、PyTorch 2.4.1+cu121、NumPy 和 Matplotlib。绘图使用微软雅黑或同类中文字体。换环境时请修改上面的解释器路径。

[资源检查程序](../../tools/prepare_ch14.py) 默认仅校验。新机器可在下列分组中选需要的一行。下载只补充缺少的文件，在项目内校验成功才放到正式位置。若已有文件校验失败，请对照下表核实版本。

```powershell
& $py tools/prepare_ch14.py ptb --download
& $py tools/prepare_ch14.py glove --download
& $py tools/prepare_ch14.py wiki --download
& $py tools/prepare_ch14.py
```

原文件保存在 `data/ch14/`，不解压 ZIP。PTB 和 GloVe 来自教材使用的 D2L 镜像。WikiText-2 使用 [PyTorch 示例中的分词文件](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2)，保留原始字节，重命名后读取。没有使用测试文件评估或调参。

| 小节 | 来源及本地文件名 | 文件指纹 |
| --- | --- | --- |
| 14.3、14.4 | [ptb.zip](https://d2l-data.s3.amazonaws.com/ptb.zip) | SHA-1 `319d85e578af0cdc590547f26231e4e31cdf1e42` |
| 14.7 | [glove.6B.50d.zip](https://d2l-data.s3.amazonaws.com/glove.6B.50d.zip) | SHA-1 `0b8703943ccdb6eb788e6f091b8946e82231bc4d` |
| 14.9、14.10 | [train.txt](https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt) 存为 `wiki.train.tokens` | SHA-256 `9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f` |
| 14.10 | [valid.txt](https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt) 存为 `wiki.valid.tokens` | SHA-256 `f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8` |

## 怎样解释两次训练

**14.4**　用 PTB 训练文件前 12000 行、验证文件前 900 行。词频门槛为 10，去除原有未知词后保留 2868 个词。训练集决定词表、下采样和噪声分布。保留概率取 1 和 √(0.0001 / 相对词频) 中较小者。沿用固定半径 2，每个正例配 4 个噪声，噪声按词频的 0.75 次方加权。共 248446 个训练正例。为在同一批问题上观察过拟合，各轮复用负样本。两张 48 维表用 Adam，学习率 0.018，批量 512。验证损失衡量词对分类，不能直接当作所有下游任务的成绩。

**14.10**　从 WikiText-2 的训练与验证文件分别取 4096、512 对。沿用教材的词级处理，转成小写、跳过标题，按独立的句点切句。选相邻且各长 4–22 词的片段，一半换成其他段落的第二句。4096 项词表仅由训练数据建立，含 5 个特殊词元。最长 48 个位置，特殊词和未知词不做遮词目标。训练中固定选中的 15803 个目标，验证固定 1928 个。两层、四头、宽 64，前馈层宽 128，共 607234 个可训练参数。AdamW 学习率 0.0015，批量 64，梯度范数上限 1，运行 240 步并单独重跑前 20 步。

遮词任务从训练目标中选出最频繁的 the，若始终猜它，能答对 157 个验证目标。下一句正负各半，始终猜同一类也能答对 256 个。训练结果只用于理解原始 BERT 的两个目标。句对是否相邻的准确率仍在这一基准水平。取出一句的表示后，另加三个填充位，有效位置输出最大绝对差约 0.00000048。

14.4 和 14.10 使用一张 RTX 4060 Laptop GPU，其余节在 CPU 上运行。每节记录主种子，划分、下采样等额外种子保存在 [ptb.py](../../lessons/ch14/ptb.py) 和 [10_pretrain.py](../../lessons/ch14/10_pretrain.py)。设备和软件版本会影响末位数字。本机 PyTorch 提示未编译 Flash Attention，两次训练均正常结束。

## 更新讲义

仅在维护正式材料时用 `--record` 覆盖相应记录。核对图文和数值后，运行 `python tools/build_ch14_reader.py` 重建离线内容。用文档工具环境执行 `python tools/build_study_pdfs.py --section 14.1`，节号换成需要更新的那一节。每册三页，含两幅程序实测图。复现实验与学习掌握分别记录。
