# 15.3 情感分析：使用卷积神经网络

教材 PDF 第 730-736 页，正文第 712-718 页。[图解实验](../../reports/ch15/index.html#s3) · [程序](../../lessons/ch15/03_textcnn.py) · [PDF](<../../output/pdf/15.3-情感分析：使用卷积神经网络-实验手册.pdf>) · [复现条件](../../reports/ch15/verification.md)

## 01 一段短语出现在句首还是句尾，卷积怎样把它找出来？

继续读上节那条先批评、后赞扬的短评。要找 story was slow 这样的局部表达，可以用同一组参数先读前三个词，再向右移动一个词。每个位置得到一个响应，表示这一段与当前卷积核学到的模式有多匹配。

textCNN 用多种宽度寻找不同长度的模式。每个通道沿整句话取最大值，再把各通道的峰值拼起来分类。它能保留某种模式曾经出现的信号，单独看这个最大值却不知道它出现在哪里、出现过几次。

### 9 个词，步幅 1，无额外填充

| 窗口宽度 | 有效起点个数 |
| --- | --- |
| 3 个词 | 9 − 3 + 1 = 7 |
| 4 个词 | 9 − 4 + 1 = 6 |
| 5 个词 | 9 − 5 + 1 = 5 |

<!-- side -->

### 先手算一次最大时间汇聚

一个通道在三个位置得到 −1、0.8、0.3，经过 ReLU 后是 0、0.8、0.3，再取最大值，留下 0.8。另一个通道独立取自己的峰值。本例每种宽度有 32 个通道，最后合成 96 个数。

每个词同时查两张 50 维的表。一张固定，保留原来的词义信息，另一张随影评任务调整。拼成 100 维以后，卷积只沿词序列滑动。跨过真实句尾的窗口会被屏蔽。

<!-- pagebreak -->

## 02 从峰值回到原句里的三个词

![展示第一组卷积里峰值最高的一个通道。横轴从 1 起数，橙色标出该通道的最大响应。](../../reports/ch15/figures/15_3.png)

从第 6 个词开始，窗口覆盖 the ending was，响应约 0.84。它只贡献 96 个数中的一个。要判断好评还是差评，还要看其他通道以及分类层怎样使用这些数。

<!-- side -->

### TextCNN.responses 和 forward

```python
x = torch.cat([self.fixed(ids),
               self.tuned(ids)], -1)
x = x.transpose(1, 2)
y = conv(x).relu()
peaks = [r.amax(dim=2)
         for r in self.responses(ids)]
```

把两处关键行放在一起读。cat 沿最后一维拼接。transpose 换成一维卷积需要的 [批量, 通道, 词数]，conv 在词数方向滑动。

responses 先把碰到填充的无效窗口清零。ReLU 后的响应都非负，amax(dim=2) 会在每个通道里保留最大的一个值。

<!-- pagebreak -->

## 03 让所有通道一次只看一个词

打开 `lessons/ch15/03_textcnn.py`，在项目根目录的 PowerShell 中执行前两行。看完图再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch15/03_textcnn.py --guided
& $py lessons/ch15/03_textcnn.py --wide 0
```

先手动数到第六个词，核对原图。再运行第三行，观察最强窗口和验证准确率是否一起改变。

### 随堂练习

一条评论有 8 个有效词，卷积窗口宽 3、步幅 1，只允许完整窗口。能得到几个有效起点？

在 `exercises/ch15/03_textcnn.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch15/03_textcnn.py
```

<!-- side -->

### 改参结果　wide = 0

![宽度为 1 时峰值落在 wonderful。两组都答对 630/800 条，但这句的好评概率从 56.2% 变成 89.9%。相同的准确率可以来自不同的预测。](../../reports/ch15/figures/15_3_compare.png)

### 接到 15.4

前三节都给整条影评一个标签。下一节换成两句话，判断第二句能不能从第一句推出来。

运行图保存在 `artifacts/ch15/figures/15_3.png`。
