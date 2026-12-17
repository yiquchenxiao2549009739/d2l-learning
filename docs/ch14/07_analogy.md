# 14.7 词的相似性和类比任务

教材 PDF 第 696-701 页，正文第 678-683 页。[图解实验](../../reports/ch14/index.html#s7) · [程序](../../lessons/ch14/07_analogy.py) · [PDF](<../../output/pdf/14.7-词的相似性和类比任务-实验手册.pdf>) · [复现条件](../../reports/ch14/verification.md)

## 01 与意大利最像的词，为什么不是它的首都？

上一节讨论怎样得到词向量。现在拿来一张已经训练好的 GloVe 表，每个词有 50 个数。要找与 italy 相近的词，只需要比较方向。要问意大利的首都，还得告诉模型我们需要的是哪一种关系。

余弦相似度等于点积除以两条向量的长度之积。方向越接近，结果越接近 1。把各行先除以自身长度，就能用一次矩阵乘法为四十万个词打分。相似可以来自同类、关联甚至相反语境，不保证是同义词。

### 相同的表，两个问题

| 查询 | 想找到什么 |
| --- | --- |
| italy | 语境相近的词 |
| italy + (paris − france) | 关系对应的词 |

<!-- side -->

### 怎样把国家到首都的关系搬过去

用 paris 减 france 得到一个方向，再把这个差加到 italy 上。如果词向量里不同国家到首都的变化相近，结果应靠近 rome。想象平面上 A=(1,1)、B=(2,3)，从 C=(4,1) 走同样的 (1,2)，会到 (5,3)。

程序先用原始向量相加减，最后归一化查询并检索。排除输入词，避免给出的答案只是原题的一部分。能做对两个例子，仍然不能当作可靠的地理查询工具。

<!-- pagebreak -->

## 02 只改查询向量，两列结果就不同

![左图输入国家，右图加上从 france 指向 paris 的差。条长是余弦相似度。](../../reports/ch14/figures/14_7.png)

左图首位为 spain，约 0.862。右图首位是 rome，约 0.838。两个相似度对应两道不同的问题，不能把它们当作国家和首都的概率。

<!-- side -->

### experiment 里的两次检索

```python
near = search(vectors[c], [c])
direction = vectors[b] - vectors[a]
query = vectors[c] + direction
result = search(query, [a, b, c])
```

a、b、c 是 france、paris 和待查询国家的行号。第一行直接查国家，第三行在这个国家的向量上加关系方向。

search 会把排除行的分数设为负无穷，再用 topk(4) 找出前四行。返回行号后，还要按同一词表把行号还原成文字。

<!-- pagebreak -->

## 03 把 italy 换成 japan

打开 `lessons/ch14/07_analogy.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch14/07_analogy.py --guided
& $py lessons/ch14/07_analogy.py --japan 1
```

第一次运行会从 ZIP 读取 40 万行向量。先看左列和右列的首位，再只换国家。

### 随堂练习

若 A=(2,1)、B=(3,4)、C=(5,2)，求 C+(B−A) 的第二个分量。

在 `exercises/ch14/07_analogy.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch14/07_analogy.py
```

<!-- side -->

### 改参结果　japan = 1

![japan 的最近邻是 japanese。加上相同的国家到首都方向后，tokyo 从近邻列表的第四位升到第一位，相似度约 0.919。](../../reports/ch14/figures/14_7_compare.png)

### 接到 14.8

词表中 bank 只有一行。放进河岸和银行两句话，怎样让它从周围的词得到不同表示？

运行图保存在 `artifacts/ch14/figures/14_7.png`。
