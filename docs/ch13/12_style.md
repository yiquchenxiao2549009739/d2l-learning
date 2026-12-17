# 13.12 风格迁移

教材 PDF 第 642-650 页，正文第 624-632 页。[图解实验](../../reports/ch13/index.html#s12) · [程序](../../lessons/ch13/12_style.py) · [PDF](<../../output/pdf/13.12-风格迁移-实验手册.pdf>) · [复现条件](../../reports/ch13/verification.md)

## 01 网络参数完全不变，怎么把山景变成秋色？

前面训练分类器和分割器时，网络在变，照片固定。风格迁移把一张合成图交给优化器。固定的 VGG16 充当评判者，每一步都评价山景的结构保留了多少，纹理和配色离参考画还有多远。

内容损失比较对应位置上的特征。风格损失比较通道之间共同出现的强弱，对纹理具体出现在哪里要求较少。全变分损失惩罚相邻像素的剧烈跳动。这三项共同决定如何改像素。

### 各项损失看什么

| 项目 | 它在约束什么 |
| --- | --- |
| 内容 | 山峰和地平线的空间布局 |
| 风格 | 不同纹理特征一起出现的程度 |
| 全变分 | 相邻像素不必要的剧烈变化 |

<!-- side -->

### 为什么 Gram 矩阵能描述风格

把特征整理成 C 行、H×W 列，每行记录一个通道在所有位置的响应。两行逐位置相乘再累加，衡量它们一起出现的强度。所有通道两两计算就得到 C × C 的 Gram 矩阵。

如果将所有通道的位置按同一顺序打乱，Gram 矩阵不变，山的位置却可能变了。仅靠风格损失无法保留布局，所以还要比较内容特征。

<!-- pagebreak -->

## 02 看山脊的位置和天空的颜色

![内容来自雷尼尔山照片，风格来自秋色油画。下方展示 80 步后的合成图与未乘权重的风格差异。](../../reports/ch13/figures/13_12.png)

看山脊是否还在原处，再看橙蓝纹理出现在哪儿。本次风格差异约从 0.00364 降到 0.00010。这说明选定的统计量变近了，视觉效果还要看图。

<!-- side -->

### experiment 把谁交给 Adam

```python
image = content.clone().requires_grad_()
optimizer = torch.optim.Adam([image], lr=.03)
# 每次重新前向后
loss = structure + style * 100 * texture + 2 * tv
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

复制一份内容图，打开像素求导。优化器列表里只有 image。VGG 参数被冻结，但从合成图到损失的计算要保留梯度。

style 默认 100，风格项实际乘 10000。三个损失的天然量级不同。每步更新后还要把像素限制回 0 至 1。

<!-- pagebreak -->

## 03 去掉风格项，再看同一座山

打开 `lessons/ch13/12_style.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch13/12_style.py --guided
& $py lessons/ch13/12_style.py --style 0
```

默认运行 80 步。关注左下合成图与右上油画的色彩联系，再观察右下的风格差异曲线。

### 随堂练习

若选中层有 8 个通道，特征图为 10×12，Gram 矩阵共有多少个元素？

在 `exercises/ch13/12_style.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch13/12_style.py
```

<!-- side -->

### 改参结果　style = 0

![风格项权重为 0 时，仍有内容和全变分两项在更新像素。最终风格差异约 0.00241，画面更接近原照。](../../reports/ch13/figures/13_12_compare.png)

### 接到 13.13

已经看过图像、特征和预测怎样变化。下一节把分类从读标签做到生成一份可核对的预测表。

运行图保存在 `artifacts/ch13/figures/13_12.png`。
