# 16.6 d2l API 文档

教材 PDF 第 785-786 页，正文第 767-768 页。[图解实验](../../reports/ch16/index.html#s6) · [程序](../../lessons/ch16/06_api.py) · [PDF](<../../output/pdf/16.6-d2l API 文档-实验手册.pdf>) · [复现条件](../../reports/ch16/verification.md)

## 01 已经取过平均，为什么斜率只走了三分之一？

回到第 3 章的线性回归。5 条样本都满足 y = 4x，从斜率 0 开始，第一批放 3 条，第二批只剩 2 条。用教材工具和 PyTorch 训练同一条直线，怎样知道每一步做的计算相同？

先查本机版本和函数签名，再用一批数据验算。本机 d2l 0.17.6 的 squared_loss 返回每条样本的半平方误差。sgd 会用传入的批量大小除梯度。如果反传前已取均值，更新时还会再除一次。

### 按用途查 d2l.torch

| 教材分类 | 先找哪个入口 |
| --- | --- |
| 模型 | linreg 算线性预测，BERTModel 搭建编码器与任务头 |
| 数据 | load_array 把成对的输入和标签分批 |
| 训练 | squared_loss 算逐项损失，sgd 更新参数 |
| 公用 | try_gpu 选择设备，Timer 记录用时 |

<!-- side -->

### 用前三个样本验算第一步

每个样本的损失是预测误差的平方除以 2。对斜率求导，得到“预测减真实”乘以输入。起点预测全是 0，输入 1、2、3 分别贡献 -4、-16、-36，合计 -56。

平均梯度是 -56 除以 3。学习率 0.04，斜率减去学习率乘平均梯度，从 0 走到 0.7467。若再除一次 3，就只走到 0.2489。下一批只有 2 条，分母也要跟着变。

<!-- pagebreak -->

## 02 让两个实现按相同顺序走八步

![每轮按 3 条、2 条更新两次，连跑四轮。绿色是 PyTorch 的基准，橙色是教材函数的结果。](../../reports/ch16/figures/16_6.png)

先求和再交给 d2l.sgd，两条曲线重合。八步中最大的斜率差只有 1.11e-16，属于浮点舍入误差。第 8 步斜率达到 3.9982，已很接近虚线所示的目标 4。

<!-- side -->

### 06_api.py 的默认更新

```python
from d2l import torch as d2l
for X, Y in batches:
    pred = d2l.linreg(X, w, 0)
    terms = d2l.squared_loss(pred, Y)
    terms.sum().backward()
    d2l.sgd([w], .04, len(X))
```

as 给模块取短名字。每次循环拿到一批输入 X 和标签 Y。sum 先把损失加在一起，backward 算梯度。len(X) 给出这一批的实际条数。

这个版本的 d2l.sgd 更新后清零梯度。对照组用半平方损失的均值反传，torch.optim.SGD 直接用该梯度更新，另调 zero_grad 清理梯度。

<!-- pagebreak -->

## 03 把求和换成均值，仍交给 d2l.sgd

打开 `lessons/ch16/06_api.py`，在项目根目录的 PowerShell 中执行前两行。看完图再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch16/06_api.py --guided
& $py lessons/ch16/06_api.py --mean 1
```

先看第 1 步的斜率，再核对第 8 步。想查函数原文，可在 16.1 的笔记本中新建代码格，导入 d2l 后用 import inspect 和 print(inspect.getsource(d2l.sgd)) 查看。

### 随堂练习

某批有 4 条样本，梯度之和为 -8，学习率 0.1，当前斜率为 1。按批量平均一次，更新后的斜率是多少？

在 `exercises/ch16/06_api.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch16/06_api.py
```

<!-- side -->

### 改参结果　mean = 1

![重复平均后，第 1 步只到 0.2489，第 8 步为 3.6251。曲线仍在上升，单看趋势很难发现多除了一次。](../../reports/ch16/figures/16_6_compare.png)

### 全书回顾

从第 3 章到第 15 章，换了模型也可以这样检查。取一小批输入，写清目标和损失，追踪一次更新，再换到干净环境重跑，解释曲线为什么变了。

运行图保存在 `artifacts/ch16/figures/16_6.png`。
