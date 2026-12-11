# 10.3 注意力评分函数

教材 PDF 第 411–417 页，正文第 393–399 页。第 6 页开始跟做。

## 01 把距离核推广到可学习的评分

10.2 的高斯核先把距离变成分数，再归一化并聚合。一般注意力将这一最前端替换为 a(q,k)。若查询有 Q 个，键和值各有 K 个，输出前的权重为 (B,Q,K)，输出为 (B,Q,d_v)。最后一轴必须对应键，否则加权方向就错。

<!-- side -->

### 评分与位置筛选

评分确定倾向，遮蔽确定可用性。即使某个填充键的分数很高，也应先排除再归一化。损失掩码与注意力掩码作用在不同张量上。

<!-- pagebreak -->

## 02 为何要先遮蔽再归一化

以有效长度 3 为例，用 arange(K)<3 构造键掩码。将不可用分数设为负无穷，softmax 后对应权重为 0。一个长度给整条样本会广播到所有查询，逐查询的长度可形成不同可见窗口。

若某一行没有可用键，直接对全负无穷做 softmax 会得到 NaN。工程实现先替换这类行的临时分数，归一化后再将整行清零。本节规定这类行的输出也为零。训练启用注意力权重 dropout 时，查看的是 dropout 前的概率分布。

<!-- side -->

![加性与点积在同一遮蔽下的权重](../../reports/ch10/figures/10_3_methods.png)

两行有效权重和约为 1，全空行和为 0。对相同键，即使评分函数不同，一行可用键仍同分，因此两者都均分。

<!-- pagebreak -->

## 03 加性注意力怎样处理异维查询

加性评分先把 q 和 k 分别线性投影到共同宽度 h。逐对相加后做 tanh，再由一条学习向量投成标量。写作 a(q,k)=w 的转置乘 tanh(Wq q+Wk k)。投影可适配不同输入宽度。计算会生成沿查询、键和隐维展开的中间张量。

<!-- side -->

### 为什么不能省掉非线性

若只是对 q+k 的所有维求和，固定 q 对所有候选只增加同一常数，softmax 会抵消它。当前实现用 tanh 让查询影响各键排序。矩阵乘法也可用双线性 q W k 的转置实现异维交互。

<!-- pagebreak -->

## 04 为什么点积要除以根号维度

点积通过 q 与 k 各维乘积再相加。若每维独立且均值 0、方差 1，积的方差为 1，累加 d 项的方差约 d。除以 √d 后方差约为 1，减轻 softmax 在高维时趋向饱和。学习到的分量可能相关，所以这是尺度推导与经验策略。

<!-- side -->

![点积缩放前后的样本方差](../../reports/ch10/figures/10_3_variance.png)

未缩放在宽 8/32/128/512 的方差约为 8.25/32.49/126.82/513.26，缩放后均接近 1。

<!-- pagebreak -->

## 05 框架对照与运行边界

双精度下，将手写点积与 PyTorch 的 scaled_dot_product_attention 对齐。核对输出和对 Q、K、V 的梯度，最大差分别约 2.22e−16 与 6.66e−16。布尔遮蔽在本项目中 True 表示可读，使用框架其他接口时需查看约定。

在随机不同键上，加性与缩放点积的打分不同是正常现象。实际选择也取决于输入宽度、可用算子和训练效果。

<!-- side -->

### 走向机器翻译

10.4 使用上一时刻解码隐态作为 q，并让编码各时刻输出承担 k、v。解码每一步都会重算权重。

<!-- pagebreak -->

## 06 跟做一 过滤无效键

在项目根目录新建 `tmp/ch10_3_follow.py`，按页依次追加 Python 代码，每加一段运行一次。

先只做一行有效长度为 2 的简单遮蔽。

```python
import torch
x = torch.tensor([[1., 2., 9.]])
allowed = torch.arange(3)[None] < torch.tensor([[2]])
w = x.masked_fill(~allowed, -torch.inf).softmax(-1)
print(w.round(decimals=4).tolist(), w.sum(-1).tolist())
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch10_3_follow.py
```

约 [0.2689,0.7311,0]。若先做 softmax 再置零，无效位置仍占用原始概率。此时两项之和远小于 1。

<!-- pagebreak -->

## 07 跟做二 亲自构造异维双线性分数

用宽 2 的查询、宽 3 的键初始化一个形状正确的转换矩阵。

```python
q = torch.tensor([[2., 1.]])
k = torch.eye(3)
bridge = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
score = (q @ bridge) @ k.T
print(score.tolist(), score.softmax(-1).argmax(-1))
```

<!-- side -->

预期分数 [2,1,0]，索引 0。将 bridge 的前两列交换，最强位置变为 1。

<!-- pagebreak -->

## 08 跟做三 检查空行与梯度

从根目录导入本节项目函数，测试一行可读和一行全空的分布。

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from lessons.ch10.attention import masked_softmax
s = torch.randn(2, 3, requires_grad=True)
mask = torch.tensor([[True, False, True], [False, False, False]])
weights = masked_softmax(s, mask)
weights[0, 0].backward()
print(weights.sum(-1).tolist(), s.grad[1].tolist())
```

<!-- side -->

行和约 [1,0]，第二行梯度全 0。在两行都排空时，查询只能拿到规定的零向量。

<!-- pagebreak -->

## 09 正式复现与练习

在项目根目录执行以下命令，或在 VS Code 选择本节任务。本节使用固定种子的人工数据。去掉 `--guided` 查看完整 JSON，重写正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch10/03_attention_scoring.py --guided
& $py exercises/ch10/03_attention_scoring.py
```

打开演示改动一组键，例如将 5 个键全部复制自同一个键。比较加性/点积两份热图，恢复后再看随机不同键的差异。

<!-- side -->

### 集中反馈

完成八处 TODO，并回答教材三题。给出异维矩阵乘法的所有尺寸，解释线性求和为何会消去查询信息。
