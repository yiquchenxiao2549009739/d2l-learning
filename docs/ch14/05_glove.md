# 14.5 全局向量的词嵌入（GloVe）

教材 PDF 第 689-692 页，正文第 671-674 页。[图解实验](../../reports/ch14/index.html#s5) · [程序](../../lessons/ch14/05_glove.py) · [PDF](<../../output/pdf/14.5-全局向量的词嵌入（GloVe）-实验手册.pdf>) · [复现条件](../../reports/ch14/verification.md)

## 01 为什么 water 很常见，却不容易区分冰和蒸汽？

上节把每个中心和邻居逐对交给模型。现在先做一张共现表。读到 ice 就给它的邻居各记一笔，读完整份语料，某一格的数字就表示这两个词一起出现的次数。哪些邻居最能帮助我们区分两个词？

如果 water 在冰和蒸汽附近都常出现，它能说明二者都与水有关。solid 如果明显偏向 ice，就有助于区分固体和气体。GloVe 利用整份语料里的共现次数，让低维向量也能反映这种相对关系。

### 先用条件概率比判断偏好

| 比值大小 | 这个邻居更常跟谁出现 |
| --- | --- |
| 远大于 1 | 第一个中心 |
| 接近 1 | 两者都差不多 |
| 接近 0 | 第二个中心 |

<!-- side -->

### 把倍数关系变成向量之差

默认表中 ice 和 steam 各有 13 次共现。solid 的条件概率分别是 8/13 和 1/13，比值为 8。water 则是 4/13 比 4/13，比值为 1。两行总数不等时，要分别除以自己的行和。

取自然对数后，ln(8/1) = ln(8) − ln(1)。模型用中心词与邻居向量的点积加两项偏置逼近对数次数。比较同一列的两行时，列偏置相消，两个中心向量之差就能表达偏好。

<!-- pagebreak -->

## 02 把非零格的目标与拟合值叠起来

![左侧是为手算设计的次数，右侧是实际训练得到的数值。圆点与叉号接近，说明这个小表已拟合。](../../reports/ch14/figures/14_5.png)

看 ice 行。solid、gas、water 的次数分别是 8、1、4，对应的目标约为 2.079、0、1.386。wear 这一格没有观察到，程序直接跳过。

<!-- side -->

### experiment 里的加权平方误差

```python
i, j = torch.where(x > 0)
target = x[i, j].log()
pred = (v[i] * u[j]).sum(1) + b[i] + c[j]
loss = (weight * (pred - target).square()).mean()
```

i、j 共同定位非零格。先筛再取对数，避免计算 ln(0)。把两行向量逐项相乘再求和，就是该词对的点积。

本例权重为 min(次数/8, 1) 的 0.75 次方。罕见词对权重小，计数再高权重也不超过 1。小表拟合得准，仍需用外部任务检查词向量。

<!-- pagebreak -->

## 03 只把 ice 和 solid 的次数改成 2

打开 `lessons/ch14/05_glove.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch14/05_glove.py --guided
& $py lessons/ch14/05_glove.py --count 2
```

先看图上 solid 的橙点，再读终端的条件概率比。改动一个计数后，注意 ice 这一行的总数也变了。

### 随堂练习

某个邻居在两个中心附近的条件概率都是 0.25。前者除以后者得到多少？

在 `exercises/ch14/05_glove.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch14/05_glove.py
```

<!-- side -->

### 改参结果　count = 2

![目标变成 ln(2) 约 0.693。比例是 (2/7) 除以 (1/13)，约 3.714。若直接拿 2 除以 1，就漏掉了行总数的变化。](../../reports/ch14/figures/14_5_compare.png)

### 接到 14.6

前两种方法都要给词分配一行向量。如果测试时出现训练中没见过的 replaying，还能借用哪些信息？

运行图保存在 `artifacts/ch14/figures/14_5.png`。
