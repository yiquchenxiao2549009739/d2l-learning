# 第 15 章 · 自然语言处理应用实验记录

[离线看图页](index.html) · [七节讲义](../../docs/ch15/) · [源程序](../../lessons/ch15/) · [随堂练习](../../exercises/ch15/) · [全书进度](../../progress.md)

## 先用一个例子检查三种模型

前提是“一个穿红外套的孩子正在跑”，假设是“这个孩子正静止站立”。在同一时刻、指同一个人时，两句相互矛盾。打开本地 [15.7 看图页](index.html#s7)，在最下方切换三道题。下表来自各程序对第二题的实际输出，粗体表示每个模型给出的最高概率。

| 模型 | 蕴含 | 矛盾 | 中立 |
| --- | --- | --- | --- |
| 可分解注意力 | **39.4%** | 29.7% | 30.9% |
| BERT 只训练分类头 | **45.1%** | 24.0% | 31.0% |
| BERT 微调 | **39.4%** | 31.7% | 29.0% |

三种模型都答错了。这三道手写题只用于讲解，计分用的是另取的 900 对验证数据。做应用时既要看总体表现，也要找出它在什么句子上会出错。15.3 页面底部还可以比较两种卷积网络和双向 LSTM 对同一条短评的判断。

## 在本机复现

用浏览器打开 `reports/ch15/index.html` 可直接读图，原始语料和计算环境都不需要。想自己跑一次，在项目根目录的 PowerShell 依次执行下面三行。先看第一题右边的关系，再执行第三行交换方向。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch15/04_snli.py --guided
& $py lessons/ch15/04_snli.py --reverse 1
```

交互终端会尝试打开本次图。普通运行只更新 `artifacts/ch15/` 的 PNG 和 JSON。加 `--no-open` 只保存结果，`--cpu` 可强制用 CPU。默认图、对照图和滑块都使用讲义的实测存档。滑块只查询记录，重新训练请执行命令。

## 每节验证了什么

| 小节 | 参数与改动 | 实际观察 | 图和读数 |
| --- | --- | --- | --- |
| [15.1 影评数据](../../docs/ch15/01_imdb.md) | `--length` 128 → 64 | 3200 条训练影评共有 742155 个词。上限 128 时保留 381677 个，2366 条要截断。上限 64 时保留 202554 个，3040 条要截断。 | [默认图](figures/15_1.png) · [对照图](figures/15_1_compare.png) · [默认数据](15_1_metrics.json) · [对照数据](15_1_compare_metrics.json) |
| [15.2 双向 LSTM](../../docs/ch15/02_bilstm.md) | `--bidirectional` 1 → 0 | 双向 LSTM 末轮答对 606/800，单向答对 583/800。第三条手写短评的好评概率约为 55.5%、63.1%。 | [默认图](figures/15_2.png) · [对照图](figures/15_2_compare.png) · [默认数据](15_2_metrics.json) · [对照数据](15_2_compare_metrics.json) |
| [15.3 文本卷积](../../docs/ch15/03_textcnn.md) | `--wide` 1 → 0 | 三种窗口和只看单词两组都答对 630/800。第三条短评里，展示通道的最大响应分别落在 the ending was 和 wonderful。 | [默认图](figures/15_3.png) · [对照图](figures/15_3_compare.png) · [默认数据](15_3_metrics.json) · [对照数据](15_3_compare_metrics.json) |
| [15.4 句对关系](../../docs/ch15/04_snli.md) | `--reverse` 0 → 1 | 前提、假设分别生成 9600 × 32 的训练矩阵。第一道手写题从蕴含变为中立，交换前后均按人类判断标注。 | [默认图](figures/15_4.png) · [对照图](figures/15_4_compare.png) · [默认数据](15_4_metrics.json) · [对照数据](15_4_compare_metrics.json) |
| [15.5 词语对齐](../../docs/ch15/05_attention.md) | `--uniform` 0 → 1 | 正常对齐答对 512/900，评估时改为均匀权重后答对 510/900。第三题假设中的 running 分给前提 running 的权重约从 0.547 变为 0.125。 | [默认图](figures/15_5.png) · [对照图](figures/15_5_compare.png) · [默认数据](15_5_metrics.json) · [对照数据](15_5_compare_metrics.json) |
| [15.6 BERT 输出](../../docs/ch15/06_heads.md) | `--steps` 30 → 0 | 编码器固定。未训练的问答头选择了 a，在同一题上更新 30 次后得到 red coat。原文下标 4 到 5，包含两端。这里只检查能否拟合这道题。 | [默认图](figures/15_6.png) · [对照图](figures/15_6_compare.png) · [默认数据](15_6_metrics.json) · [对照数据](15_6_compare_metrics.json) |
| [15.7 BERT 微调](../../docs/ch15/07_finetune.md) | `--tune` 1 → 0 | 允许微调时，末轮答对 562/900，冻结旧层时为 412/900。词嵌入最大绝对改变量分别约为 0.02051 和 0。 | [默认图](figures/15_7.png) · [对照图](figures/15_7_compare.png) · [默认数据](15_7_metrics.json) · [对照数据](15_7_compare_metrics.json) |

## 怎么保证两次实验可以对照

- **15.1–15.3**　仅使用 IMDb 官方训练目录有标签的影评。小写化，清除换行标签，保留英语单词、词内撇号和数字。按清洗后文本去重并过滤标签冲突及不足五词的记录，再在每类中按文本 SHA-256 排序，前 1600 条训练、接着 400 条验证。词表只统计训练文本，低于两次的词映射为 1。词表共 18777 行，含填充和未知词。第 14 章 50 维 GloVe 匹配 17799 个词，其余使用匹配行均值，填充行置零。
- **15.2、15.3**　影评上限 128，批量 64，各训练 6 轮。Adam 学习率分别为 0.003、0.002。LSTM 每个方向宽 48，嵌入冻结。textCNN 使用固定和可训练两张词表，输出共 96 个通道。改变方向数或窗口宽度也会改变参数量。不同模型的初始化和优化条件不完全相同，分数限于本例。
- **15.4、15.5、15.7**　采用 Stanford 发布的 SNLI 训练集和验证集。按文件顺序过滤无共识、空文本和重复句对，分别取每类 3200、300 对，检查两组没有相同句对。按源文件的类别名称转换为项目编号，蕴含 0、矛盾 1、中立 2。没有使用官方测试集选择参数。
- **15.5**　同一份训练词表，两句分别保留前 32 个词，静态 GloVe、隐藏宽度 96。Adam 学习率 0.0015，批量 128，共 7 轮。两组复用种子和批次顺序，训练历史一致。改参只在评估时将两边的有效匹配分数置零，归一化后得到均匀权重。
- **15.6**　使用教材发布的两层、四头、宽度 256 的 bert.small。单文本、句对、逐词标注的随机任务头只检查形状。问答例只训练新增的起止位置线性层，起点和终点在原文八个词上分别归一化，合法区间需起点不晚于终点。
- **15.7**　复用 bert.small 的原词表、编码器和已有隐藏层。句对合计上限 48，超长时从较长的那句末尾逐词截断，训练和验证分别有 65、8 对被截断。两组都用 Adam、批量 64、3 轮，共 450 步。分类头学习率 0.001，参与更新的预训练层为 0.0001。两组沿用教材实现，固定位置表，不接入原预训练任务头。可训练参数分别有 16482563 和 771 个。
- **环境与范围**　复用 Windows 上的 openmmlab，Python 3.8.20、PyTorch 2.4.1+cu121、d2l、NumPy 和 Matplotlib。15.1、15.4 用 CPU，其余用一张 RTX 4060 Laptop GPU。各节主随机种子为 1501–1507。跨机器的数值可能略有差别。全部准确率均为教学子集上的验证结果。

## 换机器时准备资源

当前机器已经备好。仅对新副本操作时，先查看 [准备程序](../../tools/prepare_ch15.py)。生成 SNLI 子集需要 PyArrow，使用本机原有的 Anaconda 基础环境即可。训练仍然使用 openmmlab。路径不同的机器请按实际情况替换解释器。

```powershell
$prep = 'D:/Anaconda/python.exe'
& $prep tools/prepare_ch15.py --download --build
& $prep tools/prepare_ch15.py
```

- `--download` 只获取缺失的源文件，校验后才放到目标位置。已下载时，只用 `--build` 即可离线生成两个小样本 JSON。无参数时仅检查源文件。也可在脚本名后加 `imdb`、`glove`、`snli` 或 `bert` 单独准备某组。
- 15.1 需要 IMDb，15.2、15.3 另需 GloVe。15.4 需要 SNLI，15.5 再加 GloVe。15.6 只需 BERT，15.7 需要 BERT 和 SNLI。十进制概率读数保存在上表 JSON。演示程序不会自行联网。
- 已有资源可直接放在下表的位置，保留原始文件名和字节。完整 SHA-1 与 SHA-256 记录在准备程序和 [实验入口](../../lessons/ch15/lab.py) 中。本机的分段下载和整文件下载以相同文件指纹为准。

| 原始资源 | 本地位置 |
| --- | --- |
| [Stanford IMDb](https://ai.stanford.edu/~amaas/data/sentiment/) · [教材镜像](https://d2l-data.s3.amazonaws.com/aclImdb_v1.tar.gz) | `data/ch15/aclImdb_v1.tar.gz` |
| [GloVe 6B 50d 教材镜像](https://d2l-data.s3.amazonaws.com/glove.6B.50d.zip) | `data/ch14/glove.6B.50d.zip` |
| [Stanford SNLI 固定版本](https://huggingface.co/datasets/stanfordnlp/snli/tree/cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/plain_text) | 两个 Parquet 文件分别存为 `data/ch15/train.parquet`、`data/ch15/validation.parquet` |
| [D2L bert.small](https://d2l-data.s3.amazonaws.com/bert.small.torch.zip) | `data/ch15/bert.small.torch.zip` |

仅在维护讲义时使用 `--record`，它会覆盖当前参数对应的记录。核对文字与读数后运行 `python tools/build_ch15_reader.py` 重建离线内容，再使用已有文档环境执行 `python tools/build_study_pdfs.py --section 15.1`，节号可替换。原始教材、语料、词向量和模型权重均不提交。
