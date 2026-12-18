# 15.5 自然语言推断：使用注意力

教材 PDF 第 742-748 页，正文第 724-730 页。[图解实验](../../reports/ch15/index.html#s5) · [程序](../../lessons/ch15/05_attention.py) · [PDF](<../../output/pdf/15.5-自然语言推断：使用注意力-实验手册.pdf>) · [复现条件](../../reports/ch15/verification.md)

## 01 假设里多了 school，前提中有哪个词能支持它？

沿用上一节的第三题。两句都在说 child 和 running，第二句还说了 to school。如果只把两句各压成一个向量，再去比较，细节很容易丢失。可分解注意力模型先让两边逐词寻找对应内容。

先算每一对词的匹配分数。对假设中的某一个词，把它对应的那一行分数变成权重，再用这些权重对前提词向量加权平均。将原词和得到的向量拼在一起做比较。交换方向再做一次，汇总两边的比较结果后分类。

### 对齐、比较、汇总

| 步骤 | 得到什么 |
| --- | --- |
| 对齐 | 给每个词一份来自另一句的信息 |
| 比较 | 逐词提取相同和不同的线索 |
| 汇总 | 把两边的证据合成三个类别得分 |

<!-- side -->

### 读懂热图里的一行

假设只有两个候选，向量分别为 [1, 0] 和 [0, 2]。若权重为 0.75、0.25，加权结果就是 [0.75, 0.5]。较大的权重表示读入了更多对应位置的信息，不能据此断言某个词证明了假设。

即使找不到对应词，softmax 仍会把一整行权重分完。本例中 school 也会分到一行总和为 1 的权重。这正是要再做比较和分类的原因。

<!-- pagebreak -->

## 02 先看 running，再看 school

![纵轴是假设里的词，横轴是前提里的词。每个横行归一化，填充列不参与。](../../reports/ch15/figures/15_5.png)

running 分给前提 running 的权重约 0.547。school 也把约 0.443 分给 running，仍然没有给出目的地的证据。第三题的中立概率约 59.2%。

<!-- side -->

### CompareNet.forward 里的双向对齐

```python
scores = (self.attend(a) @
          self.attend(b).transpose(1, 2))
ab = align(scores, vb)
ba = align(scores.transpose(1, 2), va)
matched_b = ba @ a
```

a 是前提，b 是假设。这里的 @ 在每条样本内做矩阵乘法。把两个词序列的轴交换，就能从另一边发起查询。

align 把填充列分数设为负无穷，再沿最后一维做 softmax。两次归一化的分母不同。热图用 ba，最后一行计算假设每个词读到的前提信息。

<!-- pagebreak -->

## 03 评估时把注意力换成均匀权重

打开 `lessons/ch15/05_attention.py`，在项目根目录的 PowerShell 中执行前两行。看完图再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch15/05_attention.py --guided
& $py lessons/ch15/05_attention.py --uniform 1
```

先观察颜色最深的格子，再运行第三行。两次训练条件一致，改动只发生在评估时，程序会从同一种子重新训练。

### 随堂练习

假设有 4 个词，前提有 6 个有效词。假设的每个词都看向前提全部词，未填充的对齐表共有几个格子？

在 `exercises/ch15/05_attention.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch15/05_attention.py
```

<!-- side -->

### 改参结果　uniform = 1

![8 个前提词各占 0.125。中立概率变为约 56.3%。900 对验证题从答对 512 对变为 510 对。这次差距很小，单次实验不足以证明稳定优势。](../../reports/ch15/figures/15_5_compare.png)

### 接到 15.6

本节专门为句对设计了网络。下一节复用预训练 BERT，先弄清应该从哪些位置读取答案。

运行图保存在 `artifacts/ch15/figures/15_5.png`。
