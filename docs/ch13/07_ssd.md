# 13.7 单发多框检测（SSD）

教材 PDF 第 606-617 页，正文第 588-599 页。[图解实验](../../reports/ch13/index.html#s7) · [程序](../../lessons/ch13/07_ssd.py) · [PDF](<../../output/pdf/13.7-单发多框检测（SSD）-实验手册.pdf>) · [复现条件](../../reports/ch13/verification.md)

## 01 怎样一次前向就给出目标分数和位置？

现在把 13.3 至 13.6 接起来。对每张香蕉图，特征提取器给出两层网格，每个格子放一个锚框。SSD 在同一次前向里给所有候选预测分数与偏移量，随后再解码和去重。

训练需要两种反馈。每个候选都要学会区分前景和背景，只有匹配上真实香蕉的正例才需要学习往哪儿移动。背景没有要贴近的香蕉框，让它也参与位置回归会引入错误监督。

### 训练的两条反馈

| 候选 | 参与哪些计算 |
| --- | --- |
| 匹配目标 | 分类与位置回归 |
| 背景 | 只参与分类 |

<!-- side -->

### 跟着一张图数输出

图像缩放至 128 × 128。16 × 16 层有 256 个小锚框，8 × 8 层有 64 个较大框。共 320 个候选，每行放 1 个前景分数和 4 个偏移。

每张图保证最佳匹配为正，其余 IoU 至少 0.45 也为正。位置用相对中心偏移、宽高比值的对数表示。推理时按相反步骤还原框。

<!-- pagebreak -->

## 02 用真实标注检查最高分框

![冻结预训练 MobileNetV2 的特征提取部分，训练两层检测头。图片依次是固定的前三张验证图。](../../reports/ch13/figures/13_7.png)

先看黄色虚线与青色实线之间的距离。训练 12 轮后，64 张验证图的平均 IoU 约 0.589，其中 50 张达到 0.5。这里只查每图最高分框。常用的 mAP 还要考虑置信度排序、误检和漏检等。

<!-- side -->

### 读 experiment 的损失计算

```python
scores, shifts = model(fine[ids],coarse[ids])
active = pos[ids]
loc = F.smooth_l1_loss(shifts[active],
                       delta[ids][active])
loss = cls + 2 * loc
```

fine 和 coarse 分别传入两层特征。active 是布尔选择表。`shifts[active]` 和目标用完全相同的选择表，只留下正例。

cls 是全部候选的二元分类损失。前景稀少，本例给正类加权。loc 比较预测偏移和真实偏移，乘 2 调整两类误差的相对比重。两项一起反传。

<!-- pagebreak -->

## 03 只训练一轮，观察框移到哪里

打开 `lessons/ch13/07_ssd.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch13/07_ssd.py --guided
& $py lessons/ch13/07_ssd.py --epochs 1
```

用 384 张训练、64 张验证。每次都从同一起点开始。先看三张图，再核对终端的达标数。

### 随堂练习

本例每个候选输出 5 个数。若有 100 个候选，一张图总计输出几个数？

在 `exercises/ch13/07_ssd.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch13/07_ssd.py
```

<!-- side -->

### 改参结果　epochs = 1

![只训练一轮，平均 IoU 约 0.133，达到 0.5 的只有 4 张。对照黄色虚线，就能看到误差来自哪里。](../../reports/ch13/figures/13_7_compare.png)

### 接到 13.8

SSD 同时给密集候选打分。下一节换条思路，先选出值得看的区域，再对每个区域细分。

运行图保存在 `artifacts/ch13/figures/13_7.png`。
