# 14.6 子词嵌入

教材 PDF 第 692-696 页，正文第 674-678 页。[图解实验](../../reports/ch14/index.html#s6) · [程序](../../lessons/ch14/06_subword.py) · [PDF](<../../output/pdf/14.6-子词嵌入-实验手册.pdf>) · [复现条件](../../reports/ch14/verification.md)

## 01 没见过 replaying，为什么还能利用 play？

如果整词才有编号，play 和 playing 各占一行，replaying 第一次出现时就可能只剩一个未知词编号。观察这个新词，我们其实见过它的好几个部分。子词方法把这些可复用的部分保留下来。

fastText 可以把一个词拆成重叠的字符片段，再把片段向量相加。字节对编码 BPE 则从小单位出发，反复合并训练文本中最常相邻的一对。前者在这里负责组合表示，后者负责决定一串字符如何切段。

### 从 play 这四个字母看区别

| 方法 | 结果举例 |
| --- | --- |
| 重叠三元组 | pla、lay 共享两个字符 |
| BPE | 合并为 pl 后得到 pl、a、y |
| 遇到新词 | 沿用已学片段或规则 |

<!-- side -->

### 亲手做第一次合并

训练词 play、player、playing、replay、replayed 的频数分别为 6、4、5、2、2。相邻的 p 和 l 共出现 19 次。它与其他几对并列第一，本例按遇到的先后取 p 与 l，得到新符号 pl。下一次统计才会出现 pl 与 a。

把训练得到的同一组规则按原顺序用于新词。某条规则找不到匹配，当前切分就保持不动。这里用字符演示 BPE，实际系统也可从字节开始。切出来的片段未必有独立词义。

<!-- pagebreak -->

## 02 上面看不重叠的切分，下面看滑动的片段

![replaying 整词不在训练词表里。最下面每个三元组都曾出现在某个训练词里。](../../reports/ch14/figures/14_6.png)

前五次合并已经得到 r、e、play、ing。第六条要把 play 和 e 连起来，它在 replaying 里用不上。下方三元组却能跨越这些切分边界。

<!-- side -->

### 在 experiment 中统计相邻对

```python
for w, parts in vocab.items():
    for pair in zip(parts, parts[1:]):
        freq[pair] += counts[w]
pair, times = freq.most_common(1)[0]
```

parts[1:] 从第二项起取。zip 把它与原序列并排读，每次读到两个相邻符号。计数要乘词在训练资料中出现的次数。

另一路给词首尾加边界，窗口每次向右移一格，取三字符片段。这里用随机小向量核对求和，实际 fastText 会用预测任务学习这些向量。

<!-- pagebreak -->

## 03 只允许前两次合并

打开 `lessons/ch14/06_subword.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch14/06_subword.py --guided
& $py lessons/ch14/06_subword.py --merges 2
```

先对照上下两排，数清 BPE 有几段。再运行第三行，检验三元组是否也会变化。

### 随堂练习

只考虑 BPE 当前序列 [p, l, a, y]。应用一次把 p 和 l 合并为 pl 的规则后，还有几段？

在 `exercises/ch14/06_subword.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch14/06_subword.py
```

<!-- side -->

### 改参结果　merges = 2

![两次合并后是 r、e、pla、y、i、n、g，共 7 段。三元组仍是 9 个，本例的窗口宽度和原始拼写都没有变化。](../../reports/ch14/figures/14_6_compare.png)

### 接到 14.7

知道怎样给词分配表示之后，下一节加载别人训练好的向量，直接用它检索近邻和关系。

运行图保存在 `artifacts/ch14/figures/14_6.png`。
