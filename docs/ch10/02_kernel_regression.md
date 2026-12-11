# 10.2 注意力汇聚：Nadaraya-Watson 核回归

教材 PDF 第 404–411 页，正文第 386–393 页。第 6 页开始跟做。

## 01 从邻近样本估计未知函数

10.1 用分数挑更相关的键。回归任务以待预测坐标 x 为查询。训练坐标 x_i 作键，观测 y_i 作值。附近样本通常更相关。Nadaraya-Watson 将每个邻居按核相似度加权后平均。

<!-- side -->

### 实验对象

f(x)=2 sin(x)+x 的 0.8 次方，x 取 [0,5]。训练标签加标准差 0.5 的噪声。验证和测试使用两套不同位置网格及无噪声真值，分别用于选带宽与报告误差。

<!-- pagebreak -->

## 02 从核相似度推到 softmax

高斯核权重与 exp(−(x−x_i)²/(2σ²)) 成正比。所有键的核值相加充当分母，使权重和为 1。用 softmax 计算这个归一化，权重矩阵形状是 (查询数,键数)。预测就是矩阵乘值向量，计算中无需先做指数再手工除分母。

σ 越小，权重越集中，容易跟着单个带噪观测；σ 较大时，权重铺得更宽，能平均噪声，也可能磨平峰谷。在所有键与查询的距离都相对于 σ 很小时，输出趋向训练标签均值。

<!-- side -->

### 教材的记号

教材把分数写为 −((x−x_i)w)²/2，w=1/σ。增大 w 等于缩小带宽。用对数参数化 σ 可以确保带宽为正。

<!-- pagebreak -->

## 03 用验证选择固定带宽

训练前 50 点作为键。验证比较 σ 为 0.10、0.20、0.40、0.65、1.0、2.0 的结果，最小验证 MSE 在 σ=0.20，约 0.07200。冻结 σ 后在另一网格计分。均值基线 MSE 0.853402，固定核 0.075886。

固定核本身没有通过梯度拟合参数。用验证挑 σ 仍属于调参，选定后才报告冻结设置的测试结果。若真实数据的目标含噪声，测得的误差也会包括无法预测的部分。

<!-- side -->

![固定核、学习带宽和均值预测](../../reports/ch10/figures/10_2_curve.png)

散点是带噪观测，曲线是同一批样本的插值或平滑结果。观察 0 附近和边界处键数少时怎样改变拟合。

<!-- pagebreak -->

## 04 用留一法学习带宽

训练时用每个 x_i 轮流做查询，遮蔽相同编号的键 i，再由其他样本预测 y_i。否则 σ 很小时，模型几乎直接复制自己的标签，得不到泛化所需的信号。程序通过 Adam 学习 s，令 σ=exp(s)。拓展组令 s=a+b(x−2.5)，允许带宽随查询移动。

全局学得 s≈−1.8267，σ≈0.161，教材等价 w≈6.21。相比验证选择的 σ=0.20，核通常更尖。全局/查询依赖模型的测试 MSE 为 0.077061/0.076683，均略高于固定验证方案。查询依赖模型的 b≈0.00458。

<!-- side -->

![固定与学习带宽的读取范围](../../reports/ch10/figures/10_2_weights.png)

纵轴为查询，横轴为从小到大排列的训练键。读取区间由带宽和距离共同决定。σ 不是模型能记住的一个键位。

<!-- pagebreak -->

## 05 样本量怎样改变结果

把同一随机流前 25、50、100、200 个观测作为逐步扩大的训练集，沿用 σ=0.20、同一测试网格。对应 MSE 约为 0.13468、0.07589、0.02944、0.02614。随本例样本覆盖增加，查询附近有更多可用邻居。本例是固定带宽的样本量对照，别的噪声、边界与分布可能改变顺序。

<!-- side -->

### 可做的新模型

查询依赖带宽已经是一个参数化扩展。进一步可用小网络预测 log σ(x)，继续使用留一损失。网络更灵活时要重新检查验证误差、边界外推和权重是否过度尖锐。

<!-- pagebreak -->

## 06 跟做一 手算高斯权重

在项目根目录新建 `tmp/ch10_2_follow.py`，按页依次追加 Python 代码，每加一段运行一次。

只用三个键和一个查询，先看距离对权重的影响。

```python
import torch
q = torch.tensor([1.1])
k = torch.tensor([0., 1., 2.])
v = torch.tensor([0., 2., 1.])
sigma = .3
score = -.5 * ((q[:, None] - k) / sigma).square()
alpha = score.softmax(-1)
print(alpha.argmax(-1), float((alpha @ v)[0]))
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch10_2_follow.py
```

最强是键索引 1，预测约 1.986。改 σ 为 5，输出接近三个值的均值 1。恢复 σ 再走下一步。

<!-- pagebreak -->

## 07 跟做二 构造留一遮蔽

让每个键做一次训练查询，将自身配对键挡掉。

```python
s = -.5 * ((k[:, None] - k) / sigma).square()
leave = ~torch.eye(len(k), dtype=torch.bool)
loo = s.masked_fill(~leave, -torch.inf).softmax(-1)
print(loo.diag().tolist(), loo.sum(-1).tolist())
```

<!-- side -->

对角线全 0，每行和约 1。去掉遮蔽，最邻近的自己会主导预测。这里只有至少两个键时才有可读对象。

<!-- pagebreak -->

## 08 跟做三 读取正式带宽记录

把已生成的报告 JSON 中固定核和学习核的指标读出来。

```python
import json
from pathlib import Path
p = Path("reports/ch10/10_2_metrics.json")
record = json.loads(p.read_text(encoding="utf8"))
print(record["selected_sigma"], round(record["fixed_mse"], 5))
print(round(record["learned"]["global"]["test_mse"], 5))
```

<!-- side -->

预期 0.2、0.07589 和 0.07706。以同一指标比较，但记录带宽的选择是来自验证还是来自留一目标。

<!-- pagebreak -->

## 09 正式复现与练习

在项目根目录执行以下命令，或在 VS Code 选择本节任务。本节使用固定种子的人工数据。去掉 `--guided` 查看完整 JSON，重写正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch10/02_kernel_regression.py --guided
& $py exercises/ch10/02_kernel_regression.py
```

打开演示的 bandwidths，加入 0.15 和 0.25，用同一验证集比较后恢复。不使用测试 MSE 来挑候选。

<!-- side -->

### 集中反馈

补完八处 TODO。回答教材四题，记录增加样本量的趋势、w 与尖锐度的关系、验证如何选择 σ，以及查询依赖带宽的参数与权重图。
