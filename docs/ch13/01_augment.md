# 13.1 图像增广

教材 PDF 第 567-575 页，正文第 549-557 页。[图解实验](../../reports/ch13/index.html#s1) · [程序](../../lessons/ch13/01_augment.py) · [PDF](<../../output/pdf/13.1-图像增广-实验手册.pdf>) · [复现条件](../../reports/ch13/verification.md)

## 01 图放大回原尺寸，信息也回来了吗？

上一章把数据准备放到 GPU 计算的同时。今天先看准备阶段做什么。假设训练集中只有一张猫照，如果模型记住了沙发的位置，换个背景就可能认不出猫。我们想让它在多个视角和颜色下仍认出同一个对象。

图像增广在取训练样本时改变图像，让模型在外观变化中找到稳定线索。判断增广是否合适，先问变换后原标签还成立吗？水平翻转通常保留猫的类别。裁掉头和躯干只剩沙发，继续贴“猫”就会教错。

### 翻转时，哪些标签要跟着动

| 任务 | 怎么处理 |
| --- | --- |
| 猫狗分类 | 保留原类别 |
| 目标检测 | 翻转框的左右边界 |
| 语义分割 | 同步翻转像素标签图 |

<!-- side -->

### 先算裁剪留下多少画面

原图宽 500、高 400。两边各保留 70%，新区域宽 350、高 280。保留面积是 0.7 × 0.7 = 0.49。再插值回 500 × 400，新增的像素来自保留区域的邻居。

训练时可以随机抽变换。验证时固定处理流程，才知道变化来自模型还是换了一批视角。检测框和分割掩码还须同步变换。

<!-- pagebreak -->

## 02 先看猫耳朵，再看画面边缘

![左上是输入，右上翻转。下行先裁剪并放大，再降低饱和度。](../../reports/ch13/figures/13_1.png)

观察下排。猫在画面里更大，但边缘的背景被丢掉了。对比下排两图，饱和度只改变颜色，猫的位置没有变化。

<!-- side -->

### experiment 里的三次变换

```python
mirrored = TF.hflip(original)
patch = TF.center_crop(original, size)
restored = TF.resize(patch, [h,w], antialias=True)
colored = TF.adjust_saturation(restored, 0.25)
```

TF 是 torchvision 的图像变换工具。第二行从原图裁中心区域，第三行统一尺寸。注意 PIL 的 size 先报宽，裁剪和缩放参数却先写高。

这里固定中心便于比较。随机训练时可在每次取样时改变裁剪位置。程序还会翻转两次，逐像素检查是否回到原图。

<!-- pagebreak -->

## 03 把边长保留比例降到 45%

打开 `lessons/ch13/01_augment.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch13/01_augment.py --guided
& $py lessons/ch13/01_augment.py --crop 45
```

终端显示高 280、宽 350，保留面积 49%。看左上和左下，先找出被裁掉的内容。

### 随堂练习

两边各保留一半，保留面积占原图百分之几？填百分数的数值。

在 `exercises/ch13/01_augment.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch13/01_augment.py
```

<!-- side -->

### 改参结果　crop = 45

![保留面积降到 20.25%。原标签是否仍可靠，取决于这个小区域里还剩什么。](../../reports/ch13/figures/13_1_compare.png)

### 接到 13.2

有了不同视角，样本仍可能很少。下一节试试借用另一个模型已经学会的特征。

运行图保存在 `artifacts/ch13/figures/13_1.png`。
