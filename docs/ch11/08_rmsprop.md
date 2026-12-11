# 11.8 RMSProp 算法

教材 PDF 第 500–503 页，正文第 482–485 页。第 5 页开始跟做。

## 01 让陈旧梯度逐渐淡出

AdaGrad 不断增加平方历史，训练长了有效步长可能过小。RMSProp 用 s_t=γs_(t−1)+(1−γ)g_t² 替代总和。每步按 Δ=ηg/(√s+ε) 更新。平方量的指数加权记住近期的梯度尺度，对梯度尺度变化更灵活。教材把 ε 放根号内，本项目使用非中心化 PyTorch 的根号外形式。

<!-- side -->

![不同 γ 对梯度尺度变化的反应](../../reports/ch11/figures/11_8_memory.png)

开始 8 步梯度 6，随后变为 0.3。γ 越接近 1，旧历史通常留得越久。前期零初值也会影响比较。

<!-- pagebreak -->

## 02 理解 γ、早期状态和边界

若梯度大小恒定，s_t=g²(1−γ^t) 从零接近 g²。γ 大时启动建立尺度慢、旧观测衰减也慢。粗略记忆跨度约 1/(1−γ)。γ=1 时零初值永远保持为零，除数只剩 ε，本机例 g=0.25、η=0.03、ε=1e−8 给增量 750000。

第 40 步，γ=0.8/0.95/0.99 的历史约为 0.1137/2.4197/2.0411。0.99 的前 8 步只积累少量权重，因此固定有限步的值未必比 0.95 大。

<!-- side -->

### 是否随训练调整 γ

可保持 γ 不变，先调学习率；也可根据梯度尺度变化做受控对照。调整 γ 需要区分零初值、平滑长度和实际末步 PPL/MSE。

<!-- pagebreak -->

## 03 旋转实验与 AdaGrad 的联系

RMSProp 仍沿坐标分别取平方、平均与除法，因此也依赖坐标系。同初值一起旋转的椭圆二次目标，100 步末损失约从 0.1071 变到 0.5460。梯度方向的耦合影响对角缩放，重新调率可能得到不同结果。

<!-- side -->

![RMSProp 在原轴和旋转轴的损失](../../reports/ch11/figures/11_8_rotation.png)

轴对齐模型可以用每轴独立的预条件，旋转后相同方差估计的含义改变。

<!-- pagebreak -->

## 04 在真实回归与图像上核对

Airfoil B=32、250 步：γ=0.9、率 0.03 验证 MSE 0.44299，指定测试 0.49918。γ=0.5/0.99 的验证为 0.44147/0.44472；率 0.01、γ=0.9 为 0.44243。固定梯度 12 步的内置/手写一致。

Fashion-MNIST 同 1,600/600、4 轮 52 步。率 0.003 与 0.01 的末轮验证准确率约 66.83% 与 70.67%。

<!-- side -->

### 两项测量的职责

合成实验给出具体变量解释。真实数据对照比较选定预算的结果。两种图像率的表现无法直接迁移到新网络。

<!-- pagebreak -->

## 05 跟做一 写出梯度平方的 EMA

在项目根目录新建 `tmp/ch11_8_follow.py`，把下面三段 Python 依次追加，每次追加后运行。

先手算 g=2 与 g=1 的两步。

```python
import torch
mean_square = 0.
for g in (2., 1.):
    mean_square = .9 * mean_square + .1 * g**2
    print(round(mean_square, 5))
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch11_8_follow.py
```

预期 0.4、0.46。若改成无折扣的累加，则为 4、5。

<!-- pagebreak -->

## 06 跟做二 观察当前梯度不变时的更新

让历史尺度不同，比较新步长。

```python
g = torch.tensor(0.3)
old = torch.tensor([36., .09])
s = .9 * old + .1 * g.square()
print((.03 * g / (s.sqrt() + 1e-8)).tolist())
```

<!-- side -->

第二项约 0.03，第一项更小。把旧尺度替换为相同值，两步长相同。

<!-- pagebreak -->

## 07 跟做三 检查 γ 等于 1 的极端

保持零初值，观察除数。

```python
s = torch.zeros(())
gamma = 1.
g = torch.tensor(.25)
s = gamma * s + (1 - gamma) * g.square()
print(float(s), round(float(.03 * g / (s.sqrt() + 1e-8))))
```

<!-- side -->

预期 0 和约 750000。γ=0.9 时分母会使用新梯度平方。

<!-- pagebreak -->

## 08 正式复现与练习

在项目根目录执行，或在 VS Code 选择本节任务。缺少 Airfoil 文件时加 `--download`。去掉 `--guided` 可查看详细 JSON。临时改参时保留原始记录，需重建正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch11/08_rmsprop.py --guided
& $py exercises/ch11/08_rmsprop.py
```

打开演示 forgetting，将梯度由大变小的切换时间改为第 16 步，观察哪些状态受近期梯度影响最大，再恢复。

<!-- side -->

### 集中反馈

完成八处 TODO；按教材四题解释 γ=1、旋转、Fashion-MNIST 学习率对照及 γ 的敏感性。
