# 15.2 情感分析：使用循环神经网络

教材 PDF 第 726-729 页，正文第 708-711 页。[图解实验](../../reports/ch15/index.html#s2) · [程序](../../lessons/ch15/02_bilstm.py) · [PDF](<../../output/pdf/15.2-情感分析：使用循环神经网络-实验手册.pdf>) · [复现条件](../../reports/ch15/verification.md)

## 01 从左往右读完，再从右往左读，最后用哪两个向量？

读 the story was slow but the ending was wonderful，前半句像批评，后半句有赞扬。上节已经得到一串编号。先查 GloVe 表，把每个编号换成 50 个数，再让 LSTM 边读边更新状态。它要把对整条评论有用的线索保留下来。

正向网络从开头读到末尾，反向网络从末尾读到开头。各自读完整段后都有一份摘要。拼起这两份摘要，用一个线性层产生差评、好评两个分数。训练用交叉熵，展示时再把两个得分转成概率。

### 跟着一条短评走一遍

| 环节 | 本例的形状 |
| --- | --- |
| 查表后 | 最多 128 个位置，每个 50 维 |
| 最后隐藏状态 | 每个方向 48 维 |
| 双向拼接和分类 | 96 维 → 2 个原始分数 |

<!-- side -->

### 为什么不能直接拿最后一列

如果有效词只有 9 个，剩下的 119 个都是填充。直接在 128 步上递推，后续状态仍可能受到偏置和记忆更新的影响。即使填充向量全是 0，网络也不一定保持原状。

程序告诉框架每条评论的真实长度。单层双向 LSTM 返回的 h 中，第 0 行是正向读完的状态，第 1 行是反向读完的状态。这样各方向都读到了自己的终点。

<!-- pagebreak -->

## 02 左边看整批，右边读一条

![右侧三条短评是手写例子。前两条只改 great 和 terrible，第三条含有转折。虚线表示验证集上固定猜同一类的准确率。](../../reports/ch15/figures/15_2.png)

双向模型最终答对 606/800 条。this movie was great 的好评概率为 67.3%，把 great 改成 terrible 后是 5.7%。转折句约 55.5%，模型的判断接近分界线。

<!-- side -->

### ReviewRNN.forward 中的最后状态

```python
lengths = ids.ne(0).sum(1).cpu()
packed = pack_padded_sequence(
    self.embed(ids), lengths,
    batch_first=True, enforce_sorted=False)
_, (h, _) = self.lstm(packed)
summary = h.transpose(0, 1).flatten(1)
```

ne(0) 找到非填充词，sum(1) 逐行计数。pack_padded_sequence 让循环只处理这些词。这里允许各行不按长度排序。

h 的三个轴按方向、样本、特征排列。transpose 先把样本放到最前，flatten(1) 再把两个方向各 48 个数接成 96 个。

<!-- pagebreak -->

## 03 去掉反向网络，保留同样的影评

打开 `lessons/ch15/02_bilstm.py`，在项目根目录的 PowerShell 中执行前两行。看完图再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch15/02_bilstm.py --guided
& $py lessons/ch15/02_bilstm.py --bidirectional 0
```

两次各训练六轮，冻结相同的词向量。先记录验证答对数，再比较第三条转折短评的好评概率。

### 随堂练习

单层双向 LSTM 每个方向的隐藏宽度是 32。拼接两份最终状态后，一条评论有多少个数？

在 `exercises/ch15/02_bilstm.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch15/02_bilstm.py
```

<!-- side -->

### 改参结果　bidirectional = 0

![单向模型拼接前只有一份 48 维摘要，验证答对 583/800 条。转折句约 63.1%。参数量也变少了，一次比较无法单独证明方向数的影响。](../../reports/ch15/figures/15_2_compare.png)

### 接到 15.3

LSTM 逐步读完一句话。如果只需要寻找一小段有用的表达，能否让许多窗口同时去找？

运行图保存在 `artifacts/ch15/figures/15_2.png`。
