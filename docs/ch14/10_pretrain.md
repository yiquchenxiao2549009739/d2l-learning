# 14.10 预训练BERT

教材 PDF 第 716-720 页，正文第 698-702 页。[图解实验](../../reports/ch14/index.html#s10) · [程序](../../lessons/ch14/10_pretrain.py) · [PDF](<../../output/pdf/14.10-预训练BERT-实验手册.pdf>) · [复现条件](../../reports/ch14/verification.md)

## 01 遮词预测变好了，就能判断两句话是否相邻吗？

上节做出了一批带两套答案的句对。现在把每对句子交给同一个编码器。一个分类头读所有选中位置，逐个猜原词。另一个读句首 [CLS] 的输出，判断第二句是否紧接第一句。两个头共享编码器，学习进度可能相差很大。

先对所有选中的词算平均交叉熵，再对所有句对算平均交叉熵。把两项相加后反向传播，编码器会收到两路梯度。分开记录验证指标，才看得出究竟是哪一路在进步。

### 同一批数据，两个分母

| 任务 | 本次验证集分母 |
| --- | --- |
| MLM 遮词预测 | 1928 个被选中的词 |
| NSP 下一句判断 | 512 对句子，各类 256 对 |

<!-- side -->

### 手算一个句对的两项损失

若本句对要猜两个词，真实词的概率分别为 0.5 和 0.25，MLM 损失约为 (0.693+1.386)/2=1.040。若正确句对标签得到 0.8，NSP 损失约为 0.223。合计约 1.263。批量里要分别按有效词数、句对数平均。

本例从随机参数训练两层、四头、隐藏宽度 64 的小模型。固定 4096 对训练、512 对验证。只看 240 步的学习轨迹。教材里的 BERT 预训练规模大得多。

<!-- pagebreak -->

## 02 先看左图，再把右图与虚线比较

![每 20 步在相同验证数据上测一次。右图虚线表示两种类别都给 0.5 概率时的交叉熵 ln(2)。](../../reports/ch14/figures/14_10.png)

MLM 从 8.550 降到 6.420，答对 193/1928 个目标，始终猜 the 能答对 157 个。NSP 答对 256/512，交叉熵约 0.694，仍接近均匀猜测。

<!-- side -->

### objectives 与训练循环的关键行

```python
selected = targets.ne(-100)
word_scores, pair_scores = net(
    ids, segments, selected)
mlm = F.cross_entropy(word_scores,
                      targets[selected])
nsp = F.cross_entropy(pair_scores, follows)
loss = mlm + nsp
```

selected 是布尔选择表。用它同时筛选向量和目标，确保顺序一致。每个选中词有 4096 个得分，每个句对有两个得分。

反向传播后更新参数。训练结束取 [1, 6, 64] 的逐词输出，切出 [:, 0] 得到 [1, 64] 的整句表示，可以再接分类头。

<!-- pagebreak -->

## 03 只训练 20 步，再对照第 240 步

打开 `lessons/ch14/10_pretrain.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch14/10_pretrain.py --guided
& $py lessons/ch14/10_pretrain.py --steps 20
```

观察两条曲线的纵轴。终端若提示没有 Flash Attention，这是本机的算子提示。请核对最后两项损失和输出形状。

### 随堂练习

一个批次有 3 对句子，分别选中 2、4、3 个词。遮词交叉熵总和应除以多少？

在 `exercises/ch14/10_pretrain.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch14/10_pretrain.py
```

<!-- side -->

### 改参结果　steps = 20

![第 20 步的验证损失分别为 7.052、0.735。遮词答对 157 个，恰好与固定猜 the 的命中数相同。不能单凭两项损失的总和评价句对判断。](../../reports/ch14/figures/14_10_compare.png)

### 接到第 15 章

第 15 章会把表示用于实际任务。15.1 先读带有好评和差评标签的影评，看看怎样从表示学习过渡到情感分类。

运行图保存在 `artifacts/ch14/figures/14_10.png`。
