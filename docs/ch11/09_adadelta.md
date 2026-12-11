# 11.9 Adadelta

教材 PDF 第 504–506 页，正文第 486–488 页。第 5 页开始跟做。

## 01 用过去的增量定当前增量

RMSProp 用梯度近期尺度重新缩放方向，再乘外部 η。Adadelta 还维护过去增量平方的 EMA。设 s_t=ρs_(t−1)+(1−ρ)g²，u 为增量平方历史。用 d_t=√(u_(t−1)+ε)·g/√(s_t+ε)，更新 u_t=ρu_(t−1)+(1−ρ)d_t²，随后 w←w−d_t。注意先计算新 s，分子使用旧 u。

<!-- side -->

### 为什么分子用增量

梯度的单位与参数的单位不同。两个分式相乘后，RMS 增量为分子提供参数单位，梯度用自己的 RMS 归一化。教材省略外部倍率，PyTorch 允许再乘一个默认 1 的 lr。

<!-- pagebreak -->

## 02 零初始化时为何能迈第一步

s_0和 u_0通常都为零。若 ε 也为零，分子初值为零且某些坐标出现零除。正的 ε 提供启动尺度。g=(2,−0.5)，ρ=0.9、ε=1e−5 的第一次增量约 (0.01,−0.01)，两个新平方增量历史约 1e−5。

可以直接表达 d²=g²(u_prev+ε)/(s+ε)，再写入 u，而不用显式命名 g′ 的中间平方。仍需在更新 s 后使用旧 u，避免顺序错误。

<!-- side -->

![两个历史状态的初步尺度](../../reports/ch11/figures/11_9_state.png)

s 与 u 跟踪的是不同量，数值尺度不同。图用对数轴才能同时看到两个量级。

<!-- pagebreak -->

## 03 没有外部倍率和倍率等于零

教材的写法是 w←w−d，相当于倍率 1。显式 lr=0 会令参数不动，即使内部状态仍变化。平坦点梯度为零时算法也没有离开的方向。例如从 x=0 开始最小化 x⁴−x²，梯度一直为零，除非增扰动或改初始化。

ρ 小时更重视当前梯度和当前步幅；ρ 大时保留更多历史，但从零开始建立历史比较慢。两项 EMA 相互作用，不能只用一个方向推断增量一定增大。

<!-- side -->

![三种自适应方法的二次目标](../../reports/ch11/figures/11_9_bowl.png)

本次同 100 步，AdaGrad 与 RMSProp 末损失约 0.0162、0.1071，Adadelta 约 2.7799。倍率和规则各不同，图用于观察各自的尺度。

<!-- pagebreak -->

## 04 相同切分上的真实回归比较

Airfoil 同切分、250 步与 B=32。Adadelta ρ=0.9、倍率 1、ε=1e−5 验证 MSE 0.44266，指定测试 0.49493；ρ 取 0.5 与 0.99 分别为 0.44168、0.44330。AdaGrad 与 RMSProp 同预算验证 0.44280 和 0.44299。

在这批数据上公式有效运行也不代表对所有目标有效。固定梯度下手写和内置 12 步最大差约 5.55e−17。

<!-- side -->

### 核对关键顺序

先更新梯度历史，再用旧的增量历史决定新步。最后更新参数与记录增量历史。PyTorch 在累加 u 时使用内部 d，外部倍率只作用于参数步。

<!-- pagebreak -->

## 05 跟做一 从处女步得到梯度历史

在项目根目录新建 `tmp/ch11_9_follow.py`，把下面三段 Python 依次追加，每次追加后运行。

使用同一标量梯度核对两个状态。

```python
import torch
g = torch.tensor(2., dtype=torch.float64)
rho, eps = .9, 1e-5
s = (1 - rho) * g.square()
u = torch.zeros_like(s)
d = ((u + eps) / (s + eps)).sqrt() * g
print(round(float(s), 6), round(float(d), 6))
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch11_9_follow.py
```

预期 0.4 与接近 0.01。试改变 ε，观察初始增量变化。

<!-- pagebreak -->

## 06 跟做二 检查不显式保存 d² 的写法

比较两种增量历史更新。

```python
u_a = rho * u + (1 - rho) * d.square()
u_b = rho * u + (1 - rho) * g.square() * (u + eps) / (s + eps)
print(torch.allclose(u_a, u_b))
```

<!-- side -->

预期 True。若先用新的 u 再计算分子，已经改了算法的时间顺序。

<!-- pagebreak -->

## 07 跟做三 区分倍率 1 与 0

保持同一内部分量，打印实际新参数。

```python
w = torch.tensor(3., dtype=torch.float64)
print(round(float(w - d), 6), round(float(w - 0 * d), 6))
```

<!-- side -->

分别约 2.99 与 3。再把 g 改为 0，两个结果都不移动。

<!-- pagebreak -->

## 08 正式复现与练习

在项目根目录执行，或在 VS Code 选择本节任务。缺少 Airfoil 文件时加 `--download`。去掉 `--guided` 可查看详细 JSON。临时改参时保留原始记录，需重建正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch11/09_adadelta.py --guided
& $py exercises/ch11/09_adadelta.py
```

把演示的 ρ 改成 0.8，保持学习率和 ε。记录早期及末段验证 MSE，并与原有 0.5/0.9/0.99 汇总。

<!-- side -->

### 集中反馈

完成八处 TODO。回答四题中的ρ效应、代数改写、零倍率与鞍点、三个自适应方法的对照。
