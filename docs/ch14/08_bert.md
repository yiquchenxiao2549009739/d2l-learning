# 14.8 来自Transformers的双向编码器表示（BERT）

教材 PDF 第 701-710 页，正文第 683-692 页。[图解实验](../../reports/ch14/index.html#s8) · [程序](../../lessons/ch14/08_bert.py) · [PDF](<../../output/pdf/14.8-来自Transformers的双向编码器表示（BERT）-实验手册.pdf>) · [复现条件](../../reports/ch14/verification.md)

## 01 同一个 bank，怎样从前后文读出不同的意思？

读 the river bank was wet，你会把 bank 理解为河岸。读 the city bank was busy，它更像银行。上节的静态词表给 bank 同一行向量。若想用前后文消除歧义，就要在查表后继续计算。

BERT 用 Transformer 编码器处理整段文本。每个位置能从左右两边读取线索。bank 用查询向量与其他位置的键比较，再按注意力权重汇总值向量。输入表仍可共享，计算后的每个位置已经带上这次出现的上下文。

### 进入编码器前，每个位置相加的三项

| 信息 | 它说明什么 |
| --- | --- |
| 词元向量 | 这里写的是哪个词 |
| 句段向量 | 属于第一段还是第二段 |
| 位置向量 | 在整串输入中排在哪里 |

<!-- side -->

### 保持位置相同，只改身边的词

在句首放一个汇总标记 [CLS]，句尾放分隔标记 [SEP]。从 0 数，bank 在两句中都处于下标 3，词、句段、位置三项输入相同。不同之处仅在下标 2 和 5，刚好分居左右。

若在每一层都禁止读取这两个位置，其余相同位置收到的信息也相同。只挡最后一层不够，线索可能已经传到其他位置。这里关闭随机暂退，使用相同的两层网络。

<!-- pagebreak -->

## 02 对齐 64 个分量，看变化来自哪里

![上方两排标出改动的词。下方每根柱是两句中 bank 输出向量同一维度的绝对差。](../../reports/ch14/figures/14_8.png)

查表距离为 0。上下文可见时，64 个差值分别平方、求和再开方，得到距离约 0.9587。网络仍是随机参数，这次只能说明信息可以传过来，还不能说明它学会了词义。

<!-- side -->

### bert.py 的 encode 先合并三种信息

```python
positions = torch.arange(ids.size(1),
                         device=ids.device)
x = self.word(ids) + self.segment(segments)
x = x + self.position(positions)
x = self.norm(x)
```

把源文件中的长加法拆为两行看。ids 每行是一句话。位置表按序号查一次，自动给批内每句话加上同样的位置编码。

两层自注意力之后，输出形状是 [2, 7, 64]。取 [:, 3] 就得到两份 bank 表示。net.eval() 让暂退停止随机丢弃分量。

<!-- pagebreak -->

## 03 让两层都看不到发生变化的位置

打开 `lessons/ch14/08_bert.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch14/08_bert.py --guided
& $py lessons/ch14/08_bert.py --context 0
```

先读橙色词和柱高，再执行第三行。观察灰色词出现后，bank 的查表向量与输出分别如何变化。

### 随堂练习

两句话里的 bank 在同一位置，用相同的静态词表查它。仅这一步得到几个不同的词向量？

在 `exercises/ch14/08_bert.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch14/08_bert.py
```

<!-- side -->

### 改参结果　context = 0

![把第 2 和第 5 号位置都屏蔽后，距离回到 0，所有柱都归零。两句话仍写着不同的词，但这些词无法对 bank 的计算提供信息。](../../reports/ch14/figures/14_8_compare.png)

### 接到 14.9

网络具有读取上下文的能力。怎样给它一批真正需要利用上下文才能答好的问题？下一节制作遮词和句对标签。

运行图保存在 `artifacts/ch14/figures/14_8.png`。
