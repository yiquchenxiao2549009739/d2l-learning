# 11.1 优化和深度学习

教材 PDF 第 445–450 页，正文第 427–432 页。第 5 页开始跟做。

## 01 先区分优化目标和泛化目标

第 10 章用优化器更新翻译模型，在训练集降低交叉熵。本章追问每一步为什么这样走。优化针对已经给定的目标函数，训练常最小化有限样本的平均损失。泛化对应未知分布上的期望损失。样本有限、含噪或模型容量很大时，两者会有间隙。选模型、早停和正则化通常依据验证，测试用于固定方案的评估。

<!-- side -->

### 本章路线

先看目标地形与凸性，再依次加入梯度、随机抽样、批量、动量和逐坐标缩放。最后把全局学习率随时间的变化独立出来。

<!-- pagebreak -->

## 02 几乎精确拟合训练数据会怎样

对 15 个含噪正弦观测分别用一次、三次、十二次多项式做最小二乘。十二次训练 MSE 约 0.000079，低于三次的 0.003079；无噪声评估网格上，十二次误差约 0.02909，三次约 0.000172。三种目标都用最小二乘求解，差异来自表达能力和噪声。

训练与评估误差在此对应不同标签口径：训练含噪，评估用已知正弦真值。相同训练标签下的低误差可以来自拟合波形，也可以来自拟合噪声。

<!-- side -->

![训练观测、目标函数和三种多项式](../../reports/ch11/figures/11_1_generalization.png)

在样本稀疏的区间，观察高次模型是否还能维持合理曲线。一次模型的训练/评估 MSE 为 0.004035/0.000617。

<!-- pagebreak -->

## 03 梯度零可能是怎样的点

局部最小指某个邻域内没有更低点。全局最小要求所有点的函数值都不低。非凸的一维 x cos x 可有多个局部极值。鞍点的梯度也可能为零，例如 f(x,y)=x²−y²。在原点沿 x 是谷、沿 y 是峰，Hessian 的特征值为 ±2。

梯度法从鞍点精确出发可以停住，沿负曲率方向的一点扰动则会放大。真实球在鞍面难以保持平衡也与这类不稳定方向有关。tanh 饱和区的梯度很小，优化还可能在远离好解的地方缓慢移动。

<!-- side -->

![同一鞍点的精确起步与轻微扰动](../../reports/ch11/figures/11_1_saddle.png)

本机以学习率 0.08 更新 28 次。零初态仍为零，初态 (0.001,0.001) 的 y 增到约 0.0638。梯度噪声有时帮助移动，效果依赖地形与噪声方向。

<!-- pagebreak -->

## 04 对称性为什么产生很多等价参数

将隐藏单元连同其输入权重和偏置一起重排，再按同一排列重排输出层输入权重，相当于先重新编号后再按新编号读出。输出函数保持不变。d 个可区别单元最多有 d! 种排列。若参数重复，一些排列重合，因此不同参数解的数量要加非退化条件。双精度四单元例差约 2.78e−17。

若随机对称矩阵的联合分布在整体变号下不变，M 和 −M 同分布。两者的特征值集合变号，所以谱分布对称。但可能有概率落在零上。仅知道每个条目的边缘分布对称时，仍需独立性或直接假定联合对称。

<!-- side -->

### 结合教材四题

多参数对称、梯度消失、病态方向、噪声与有限精度都能拖慢优化。分析鞍点时，可用 Hessian 的方向二次型区别向上和向下的方向。

<!-- pagebreak -->

## 05 跟做一 核对鞍点类型

在项目根目录新建 `tmp/ch11_1_follow.py`，把下面三段 Python 依次追加，每次追加后运行。

从二阶导数检查一个梯度为零的点。

```python
import torch
x = torch.zeros(2, dtype=torch.float64)
f = lambda z: z[0]**2 - z[1]**2
h = torch.autograd.functional.hessian(f, x)
print(torch.linalg.eigvalsh(h).tolist())
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch11_1_follow.py
```

预期 [-2,2]。若把负号换成正号，两个特征值都为正，原点变为严格局部最小。

<!-- pagebreak -->

## 06 跟做二 观察扰动方向

同一学习率下跟踪 5 步，检验坐标怎样被放大。

```python
point = torch.tensor([.01, .01])
for _ in range(5):
    point -= .08 * point * torch.tensor([2., -2.])
print(point.tolist())
```

<!-- side -->

x 减小，y 增大。把第二坐标改为 0，沿该理想对称轴的 y 会保持为 0。

<!-- pagebreak -->

## 07 跟做三 分开读训练和评估曲线

打开正式 JSON，检查两个误差的最优阶数。

```python
import json
from pathlib import Path
p = Path("reports/ch11/11_1_metrics.json")
rows = json.loads(p.read_text(encoding="utf8"))["generalization"]["models"]
print(min(rows, key=lambda k: rows[k]["training_mse"]))
print(min(rows, key=lambda k: rows[k]["clean_grid_mse"]))
```

<!-- side -->

预期先 12，后 3。改变噪声强度后可再次比较，这个例子的排序不是一般定理。

<!-- pagebreak -->

## 08 正式复现与练习

在项目根目录执行，或在 VS Code 选择本节任务。去掉 `--guided` 可查看详细 JSON。临时改参时保留原始记录，需重建正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch11/01_optimization_deep_learning.py --guided
& $py exercises/ch11/01_optimization_deep_learning.py
```

在演示 generalization 中把标签噪声的 0.08 改为 0.02，固定样本位置与种子。比较训练和网格 MSE 后恢复。

<!-- side -->

### 集中反馈

完成八处 TODO。解释隐藏置换为何需要在读出一侧同步修改，给出零特征值的例子，并描述球在鞍面两方向的稳定性。
