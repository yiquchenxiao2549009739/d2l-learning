# 11.2 凸性

教材 PDF 第 451–458 页，正文第 433–440 页。第 6 页开始跟做。

## 01 用线段定义集合和函数的凸性

集合里任意两点的连线都留在集合内，集合就是凸的。凸函数要求 f(λx+(1−λ)y) 不大于 λf(x)+(1−λ)f(y)。图形位于对应弦线下方，等价于其上图集为凸集。一般凸函数的局部最小是全局最小；严格凸目标若存在最优点，它至多有一个。

<!-- side -->

### 教材边界和顶点题

对紧集，取两给定点所在直线与集合交集的两极端，它们在边界。若每条边界点连线全在集合内，原两点间自然包含。顶点检查应附加凸包与闭包条件，如多面体用其顶点的全部凸组合。仅验顶点两两连边无法排除内部有洞。

<!-- pagebreak -->

## 02 由凸组合推出几条常用规则

p≥1 时，三角不等式和齐次性给出 ||λx+(1−λ)y||≤λ||x||+(1−λ)||y||。两个点都在半径 r 球内，右边不超过 r。凸函数逐点最大值仍凸，因为每个函数在混合点的上界都不超过「端点各自最大值的混合」。

逐点最小值可能破坏凸性。取 (x−1)²、(x+1)²，它们的最小值在 −1 与 1 为 0，在中点为 1。集合 Wx=b 也凸，因为线性映射保留凸组合；b=0 特别是线性子空间。

<!-- side -->

### Jensen 与切线

把二点凸性推广到有限加权平均，得到 Jensen。不等式 f(y)≥f(x)+∇f(x)·(y−x) 是可微凸函数的切线下界，可令混合权重趋近 0 推出。

<!-- pagebreak -->

## 03 二阶条件和 logsumexp

在开凸域内，二次连续可微函数凸等价 Hessian 半正定。把二阶 Taylor 公式限制在一条线，可写 f(x+ε)=f(x)+εf′(x)+ε²f″(x+ξ)/2，其中 ξ 在相应区间内。以 x⁴、x=1、ε=0.2 核对，数值反推 x+ξ≈1.0677。

对 log∑exp(z)，梯度是 softmax 概率 p，Hessian 为 diag(p)−p p 的转置积。任意向量 u 的二次型是这些 u 值按 p 计算的方差，因此非负，常数方向的方差为零。

<!-- side -->

![logsumexp Hessian 的谱](../../reports/ch11/figures/11_2_hessian.png)

本机特征值约为 0、0.08167、0.33702。零方向对应 logits 同时平移，二阶曲率为零。

<!-- pagebreak -->

## 04 处理等式约束与拉格朗日条件

优化约束 Wx=b 时，最优点上的梯度需抵消某个法向向量。对 a·x=b 的等式，引入 λ(a·x−b) 并令两种变量的一阶导数为零。若凸目标且等式可行，满足这些条件已有充分性。若是凸不等式 g≤0，则要考虑乘子非负、原问题可行与互补松弛。必要性通常还要求约束资格。

<!-- side -->

### 惩罚项与乘子

加入有限的大权重平方惩罚通常只能逼近等式。直接投影每一步能保持约束。报告的小例在直线 x+2y=1 上最小化椭圆二次函数。

<!-- pagebreak -->

## 05 为梯度步加可行投影

投影是对给定点找集合内最近点。对直线 a·x=b，将超出约束的标量残差除以 a·a，再沿法向减回去。b=0 时矩阵是 I−aa^T/(a·a)。对于一般闭凸集，投影点 p 满足 (x−p)·(z−p)≤0。把 z 分别选成两点的对方投影并相加，可得 ||p−q||²≤(p−q)·(x−y)，再由 Cauchy–Schwarz 得非扩张。

<!-- side -->

![线约束上的投影梯度轨迹](../../reports/ch11/figures/11_2_projection.png)

投影前后两点距离约 3.6401→3.5777。梯度步后投影 45 次，最优点与拉格朗日解析结果 (2.2941,−0.6471) 一致。

<!-- pagebreak -->

## 06 跟做一 检查一个非凸反例

在项目根目录新建 `tmp/ch11_2_follow.py`，把下面三段 Python 依次追加，每次追加后运行。

对两条凸抛物线取逐点最小，验中点。

```python
import torch
x = torch.tensor([-1., 0., 1.])
y = torch.minimum((x - 1)**2, (x + 1)**2)
print(y.tolist(), bool(y[1] <= (y[0] + y[2]) / 2))
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch11_2_follow.py
```

预期 [0,1,0] 和 False。换成 maximum 后中点不超过两端平均。

<!-- pagebreak -->

## 07 跟做二 自己写出一次直线投影

先算原点到直线 a·x=1 的投影，再检查等式。

```python
a = torch.tensor([1., 2.])
x = torch.tensor([0., 0.])
p = x - ((x @ a - 1) / (a @ a)) * a
print(p.tolist(), float(p @ a))
```

<!-- side -->

预期 (0.2,0.4)，右侧等于 1。换成不同 x，检查结果都在同一直线上。

<!-- pagebreak -->

## 08 跟做三 核对 logsumexp 的零曲率方向

构造其 Hessian，乘上全 1 方向。

```python
p = torch.tensor([-1., 0., 1.]).softmax(0)
h = torch.diag(p) - torch.outer(p, p)
print(torch.allclose(h @ torch.ones(3), torch.zeros(3), atol=1e-6))
print(torch.linalg.eigvalsh(h).round(decimals=5).tolist())
```

<!-- side -->

预期 True，谱除了近零项外为正。换 logits 不会改变半正定结论。

<!-- pagebreak -->

## 09 正式复现与练习

在项目根目录执行，或在 VS Code 选择本节任务。去掉 `--guided` 可查看详细 JSON。临时改参时保留原始记录，需重建正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch11/02_convexity.py --guided
& $py exercises/ch11/02_convexity.py
```

体验无约束的一步与投影后的一步。在演示 geometry 的循环中只临时打印投影前后的 a·x，验证后恢复。

<!-- side -->

### 集中反馈

完成八处 TODO。按教材八题梳理边界条件、p 球、max/min、logsumexp、仿射集合与零截距投影、二阶余项、非扩张证明。
