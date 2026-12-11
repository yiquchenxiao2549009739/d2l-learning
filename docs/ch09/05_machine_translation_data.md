# 9.5 机器翻译与数据集

教材 PDF 第 375–381 页，正文第 357–363 页。覆盖 9.5.1–9.5.5 和两道教材题。

## 01 从下一词预测变成跨语言预测

8.2 把一篇文本清洗成字符词元，8.5 用右移得到监督标签。翻译的输入是源语言序列，目标是独立的另一条序列。英句和法句长度可以不同，词汇和词频也不同，因此需要两张词表以及各自的有效长度。训练时需要保持每对源和目标对应。

本节复用教材的英法 Tatoeba 句对。压缩文件的 SHA-1 校验值来自教材，程序验证后在内存读取指定的 fra.txt。每行只取首两个制表符字段。正式实验从前 30,000 行构造短句基准，两侧各最多 9 个词元，以便之后加入 EOS 后最多 10 格。

<!-- side -->

### 数据路径与任务边界

首次运行可以加 `--download`，文件留在项目 `data/fra-eng.zip`。已经存在时直接核验。训练代码用 8,192 对，验证和测试各 512 对。这是教材原始语料的短句子集，长句翻译要另验。

先把两句变成词元，再分配集合，训练词表最后建立。第 5–8 页带你实现这条路径。

<!-- pagebreak -->

## 02 清洗和分组切分

本实验做 Unicode NFKC 规范化、统一弯撇号、转小写。把标点作为独立词元，词内撇号保留，例如 j’aime 变成 j'aime。这样英语大写形式共享频次，法语的重音仍保留。教材在标点前加空格再按空格拆，本实验的正则分词另外保留词内撇号。

源词元相同的多个译文进入同一个集合。程序先去重相同词元对，再对规范化源句计算固定哈希，20 个桶中 16/2/2 用于训练、验证、测试。用固定种子打乱后，按各集合的预算截取。拆分校验检查三组源句的两两交集为空。

<!-- side -->

### 中文或日语怎么分词

没有天然空格边界时，空格切分容易把长串当一个词。可以用词法分词、字符或子词。字符词表较小，序列往往更长；子词能共享罕见词形，需在训练集合学习切分规则；词法分词易解释，切词歧义需要处理。

保存源句分组可以防止同一句迁移到留出集。语义相似的不同来源短句仍可能分到不同集合。

<!-- pagebreak -->

## 03 词表容量与未知词

只用训练集合统计各侧频次。除四个保留词元外，频次小于阈值的词统一映射为 UNK。UNK 可参与损失。PAD 用于对齐矩阵，BOS 用于解码起点，EOS 让模型学会在哪里停止。两张词表的数字 id 只在各自词表里解释，id=4 在两侧可能表示不同词。

固定阈值 2 时，从 128 / 512 / 2,048 / 8,192 对构词表，源表依次为 66、222、649、1548。目标表依次为 68、231、703、2082。全部 8,192 对时降到阈值 1，词表变为 2749 / 4512。变更词表后需重建模型的嵌入和输出层。

<!-- side -->

![训练句对数与词表大小](../../reports/ch09/figures/9_5_vocab.png)

本次训练源/目标 UNK 率约 2.68%/4.82%，验证约 6.03%/8.90%，分母为有效词元并含 EOS。留出集只能使用训练词表查询。扩大表可能降低 UNK 率，也会提高嵌入与输出层代价。

<!-- pagebreak -->

## 04 把长短句放进一个批次

约定一条样本先保留前 W−1 个词元，再加 EOS，最后用 PAD 补到 W。记 L 为含 EOS 的非填充词元数。目标数组本身无需 BOS，9.7 会构造解码器输入时再加 BOS。源和目标各自维护有效长度。

程序构造四个张量：源索引 X、源长度 X_len、目标索引 Y、目标长度 Y_len。第一批形状分别为 (64,10)、(64,)、(64,10)、(64,)。加载器按样本索引打乱，四个数组始终一并取出。验证用原切分顺序及同一词表。

<!-- side -->

![源句和目标句的有效长度分布](../../reports/ch09/figures/9_5_lengths.png)

训练集计得源 PAD 37,105 格、目标 PAD 31,523 格。9.6 会让编码器跳过源 PAD，9.7 会让目标 PAD 的损失为零。本节不将预处理成功当作模型训练结果。

<!-- pagebreak -->

## 05 跟做一：观察法语词元

新建 `tmp/nmt_data_follow.py`，从项目根目录逐段追加并运行。用项目的 tokenizer 处理一个带重音、弯撇号和不换行空格的示例。

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from lessons.ch09.translation_data import tokenize
import torch

tokens = tokenize("J’aime les chats!")
print(tokens)
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/nmt_data_follow.py
```

预期四项 j'aime、les、chats、!。换成 `"Salut, ça va ?"`，检查逗号、问号和重音。`Path.cwd()` 让跟做文件可从根目录导入项目模块。

<!-- pagebreak -->

## 06 跟做二：构造独立词表

下面用两个短句对模拟训练集合。只传训练样本给构词表的函数。

```python
from lessons.ch09.translation_data import vocabularies

train = [(("go", "!"), ("va", "!")),
         (("go", "."), ("va", "."))]
vs, vt = vocabularies(train, min_freq=2)
print(len(vs), len(vt), vs["go"], vt["va"])
print(vt["bonjour"], vt["<unk>"])
```

<!-- side -->

预期 5、5、4、4 和 0、0。用阈值 1 改一次，两个低频标点也进入词表。两个 id=4 分别有各自语义。恢复阈值 2。

<!-- pagebreak -->

## 07 跟做三：保留 EOS 和有效长度

跟做二的目标词表只收录了 va。下面对同一句分别用宽度 5 和 2，打印 ids 反查后的词元。

```python
from lessons.ch09.translation_data import encode

phrase = ["va", "bonjour", "!"]
wide, wide_len = encode(phrase, vt, width=5)
short, short_len = encode(phrase, vt, width=2)
print(vt.to_tokens(wide), wide_len)
print(vt.to_tokens(short), short_len)
```

<!-- side -->

预期长版 [va, UNK, UNK, EOS, PAD]、有效长度 4。短版 [va, EOS]、长度 2。分别把宽度改为 1 和 6，前者只剩 EOS，后者多一格 PAD。

<!-- pagebreak -->

## 08 跟做四：从批长获得遮蔽

下面搭一个 2×5 批次，长度 Tensor 为两行的有效长度。用广播比较位置和长度，检查目标有效位置。

```python
other, other_len = encode(["va"], vt, width=5)
batch = torch.tensor([wide, other])
lengths = torch.tensor([wide_len, other_len])
valid = torch.arange(batch.shape[1])[None, :] < lengths[:, None]
print(batch.shape, valid.tolist(), int(valid.sum()))
```

<!-- side -->

预期 (2,5)，两行依次有 4 与 2 个 True，总计 6。打印被选出的 `batch[valid]`，里面应有两个 EOS。把小于改成小于等于会多算 PAD。

<!-- pagebreak -->

## 09 正式复现与综合练习

首次执行可加 `--download`，用 `--guided` 看三分集和词表规模，去掉它可读完整 JSON。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch09/05_machine_translation_data.py --guided
& $py exercises/ch09/05_machine_translation_data.py
```

打开演示 `experiment`，在 sizes 列表中插入 1024。记录两个频次阈值在 512、1024、2048 对时的变化，再恢复。这样只改词表样本量，正式切分保持固定。

<!-- side -->

完成八处 TODO。反馈时说明为什么先切分再统计词频，并写出获得源、目标独立长度的原因。教材两题要求记录样本量与词表大小关系，再为中文或日语比较词、字符、子词方案。

下一节把这批索引和源长度接进编码器。
