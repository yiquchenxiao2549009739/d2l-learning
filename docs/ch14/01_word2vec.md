# 14.1 词嵌入（word2vec）

教材 PDF 第 668-672 页，正文第 650-654 页。[图解实验](../../reports/ch14/index.html#s1) · [程序](../../lessons/ch14/01_word2vec.py) · [PDF](<../../output/pdf/14.1-词嵌入（word2vec）-实验手册.pdf>) · [复现条件](../../reports/ch14/verification.md)

## 01 只给一句 cats like milk，训练的答案从哪来？

上一章把照片变成向量，再预测犬种。现在把输入换成词。用编号能查到 cats 和 dogs，却不能说编号相差 1 的两个词就更像。换成独热向量，任意两个不同词的点积又都是 0。怎样让词与词有远有近？

把每个词放在一张可以学习的表里，表的一行就是它的向量。用 like 预测两侧的 cats 和 milk，叫跳元模型。反过来，用两侧的词猜 like，叫连续词袋模型。句子自己提供目标，这就是自监督。

### 同一句话，两种任务

| 方法 | 输入与目标 |
| --- | --- |
| Skip-gram | like → cats、milk |
| CBOW | cats、milk 的均值 → like |

<!-- side -->

### 算一遍 like 对 milk 的分数

给 like 的输入向量 [2, 0]，给 milk 的输出向量 [1, 0]。点积为 2×1 + 0×0 = 2。五个候选的分数依次是 2、0、2、−2、0。对每个分数取指数，再除以五项之和，milk 得到约 43.7%。

训练会提高真实邻居的概率。两个词常出现在相似环境里，就可能收到相似的更新。本节先固定两张二维小表来算分，14.4 再让程序真正学它们。

<!-- pagebreak -->

## 02 看箭头的起点，再读橙色条

![左图给出输入和目标，右图显示同一次 softmax。每个词在输入表和输出表各有一行。](../../reports/ch14/figures/14_1.png)

like 同时为两个邻居提供线索。每次预测一个邻居，两次共用这份分布。两项损失相加为 −ln(0.437) − ln(0.437)，约 1.656。

<!-- side -->

### experiment 里的查表和打分

```python
query = source[inputs].mean(0)
scores = target @ query
prob = scores.softmax(dim=0)
loss = -prob[labels].log().sum()
```

inputs 是输入编号列表。mean(0) 沿行求平均。只选一行时仍是原向量，选两行时得到两者的均值。@ 把每个候选和它做点积。

prob[labels] 取出正确词的概率。取自然对数、变号、求和，正确词的概率越小，损失越大。

<!-- pagebreak -->

## 03 把预测方向反过来

打开 `lessons/ch14/01_word2vec.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch14/01_word2vec.py --guided
& $py lessons/ch14/01_word2vec.py --cbow 1
```

先找两根约 43.7% 的橙色条。再执行第三行，观察橙色词的个数和左图箭头。

### 随堂练习

中心词左边有 2 个邻居、右边有 1 个。跳元模型会产生几个有方向的正词对？

在 `exercises/ch14/01_word2vec.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch14/01_word2vec.py
```

<!-- side -->

### 改参结果　cbow = 1

![两个输入向量平均为 (0, 2)，目标 like 得到 70.2%。这次只猜一个词，不能拿两次的总损失给两种模型排名。](../../reports/ch14/figures/14_1_compare.png)

### 接到 14.2

五个候选都算一次很容易。若词表有四十万行，每次更新都要给每一行打分吗？

运行图保存在 `artifacts/ch14/figures/14_1.png`。
