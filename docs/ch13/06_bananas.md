# 13.6 目标检测数据集

教材 PDF 第 602-605 页，正文第 584-587 页。[图解实验](../../reports/ch13/index.html#s6) · [程序](../../lessons/ch13/06_bananas.py) · [PDF](<../../output/pdf/13.6-目标检测数据集-实验手册.pdf>) · [复现条件](../../reports/ch13/verification.md)

## 01 一行 CSV，怎么变成图上准确的香蕉框？

前两节研究的是候选框。训练时还需要一个可靠的参照，告诉模型香蕉究竟在哪儿。教材香蕉包的每幅图有一个目标，用一行 CSV 保存文件名、类别、左上角和右下角。读取时先按文件名取图。

像素坐标依赖图像大小。为了把不同分辨率的图放在一起，可以把横坐标除以图宽，纵坐标除以图高。这样得到的位置比例在整图缩放时保持不变。文件名、类别编号均保持原样。

### 从标注表读出什么

| 字段 | 第一行的用途 |
| --- | --- |
| img_name | 找到文件 0.png |
| label | 0 在原表表示香蕉 |
| xmin、ymin、xmax、ymax | 框住香蕉的两个角 |

<!-- side -->

### 从 256 到 128

验证集 0.png 的标注是 [183, 63, 241, 112]。横向起点占宽度约 71.5%。当图宽变为 128，起点落在 91.5，和原来在图中的相对位置相同。

如果先做裁剪，需要先减去裁剪原点，并且处理跑出画面的框。本例只缩放整图。数据管道写完后，最快的核对方式就是把框重新画回去。

<!-- pagebreak -->

## 02 让坐标和图像一起缩小

![两图采用同样的版面宽度，方便观察相对位置。右图像素数量只有原图的四分之一。](../../reports/ch13/figures/13_6.png)

沿着青框看香蕉两端。图片变小，框仍包住香蕉。若框整体偏右下，先查是否忘记缩放坐标，或者读错图片编号。

<!-- side -->

### experiment 中的位置换算

```python
images = torch.stack(
    [to_tensor(img) for img in photos])
scale = torch.tensor([256,256,256,256])
relative = coords / scale
moved = relative[0] * 128
```

四张图叠成 [4, 3, 256, 256]，依次是批量、通道、高、宽。本例每图一个框，因此 coords 形状为 [4, 4]。

`scale` 按 [宽,高,宽,高] 排列，自动作用到每一行。`relative[0]` 取第一张图的框。保留小数到真正需要整数下标时，可以减少舍入误差。

<!-- pagebreak -->

## 03 换一条标注，再检查一次

打开 `lessons/ch13/06_bananas.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch13/06_bananas.py --guided
& $py lessons/ch13/06_bananas.py --index 1
```

0.png 的缩放结果应为 [91.5, 31.5, 120.5, 56]。先核对第一对坐标，再检查框是否还贴着香蕉。

### 随堂练习

原图宽 400，框的右边界 x 为 300。整图缩放到宽 200，右边界变成多少？

在 `exercises/ch13/06_bananas.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch13/06_bananas.py
```

<!-- side -->

### 改参结果　index = 1

![1.png 换了背景和位置。左上角从 (26, 86) 变为 (13, 43)，缩放规律保持不变。](../../reports/ch13/figures/13_6_compare.png)

### 接到 13.7

图、真实框、候选框已经齐了。下一节让网络读图，自己学出候选框的分数和位置修正量。

运行图保存在 `artifacts/ch13/figures/13_6.png`。
