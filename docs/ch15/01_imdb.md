# 15.1 情感分析及数据集

教材 PDF 第 722-725 页，正文第 704-707 页。[图解实验](../../reports/ch15/index.html#s1) · [程序](../../lessons/ch15/01_imdb.py) · [PDF](<../../output/pdf/15.1-情感分析及数据集-实验手册.pdf>) · [复现条件](../../reports/ch15/verification.md)

## 01 影评只读前半段，会不会把差评看成好评？

上一章让模型从文本里学表示。现在给每条影评一个真实标签，让模型学着判断观众是否喜欢这部电影。读到“开头很棒”，你可能先判好评。如果后面接着“但后面两个小时令人失望”，结论就可能变了。

IMDb 的每条评论长短不一，而一次训练要把许多条放进矩阵。先用训练集建词表，把词换成编号。短评在末尾补齐，长评只留前面若干词。电影评论的标签来自原文，截断却可能把决定这个标签的部分删掉。

### 三种编号有什么区别

| 位置 | 程序如何解释 |
| --- | --- |
| 0 | 填充，读句子时跳过 |
| 1 | 遇到一个词，词表里没有它 |
| 2 及以上 | 训练词表里的具体词 |

<!-- side -->

### 把两条短评放进三列

假设 great、film、but 分别编号 2、3、4。第一条 great film 变成 [2, 3, 0]。第二条 great film but boring 变成 [2, 3, 4]。第一条多了一个空位，第二条丢了关键的 boring。

训练集统计词频，出现少于两次的词归入未知词。验证集直接使用同一张表。输入里的 0 是填充，标签里的 0 才是差评，1 是好评。两种数字各有自己的用途。

<!-- pagebreak -->

## 02 保留多少文字，浪费多少格子

![左图按原始词数统计 3200 条训练影评，最后一栏合并长尾。橙线右边的评论需要截断。](../../reports/ch15/figures/15_1.png)

长度 128 时共保留 381677 个词，占原有 742155 个词的 51.43%。填充 27923 格，占 3200 × 128 格的 6.82%。两项分母不同，不能相加凑成 100%。

<!-- side -->

### textdata.py 的 encode

```python
x = torch.zeros(len(texts), width,
                dtype=torch.long)
for i, text in enumerate(texts):
    ids = [vocab.get(w, 1) for w in
           text.split()[:width]]
    x[i, :len(ids)] = torch.tensor(ids)
```

先建一张全零的整数表。enumerate 同时给出行号和文本。split 按空格分词，[:width] 只取开头，get 找不到词时返回 1。

最后一行只写进实际保留的编号，剩余位置自然保持为 0。用 x.ne(0)就能找出有效位置，未知词也算有效。

<!-- pagebreak -->

## 03 把长度上限从 128 改为 64

打开 `lessons/ch15/01_imdb.py`，在项目根目录的 PowerShell 中执行前两行。看完图再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch15/01_imdb.py --guided
& $py lessons/ch15/01_imdb.py --length 64
```

先读终端里的矩阵形状，再看橙线与两根柱子。改参后比较保留的词数和需要截断的评论数。

### 随堂练习

一行宽 6，实际读到 4 个词，其中 1 个是未知词。这一行有几个填充位置？

在 `exercises/ch15/01_imdb.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch15/01_imdb.py
```

<!-- side -->

### 改参结果　length = 64

![长度 64 时有 3040 条被截断，原词只保留约 27.29%。填充比例降到约 1.10%，省下了位置，也删掉了更多文字。](../../reports/ch15/figures/15_1_compare.png)

### 接到 15.2

有了词的编号，模型怎样按顺序读完一句话？下一节借用第 14 章的词向量，观察双向 LSTM 的最后状态。

运行图保存在 `artifacts/ch15/figures/15_1.png`。
