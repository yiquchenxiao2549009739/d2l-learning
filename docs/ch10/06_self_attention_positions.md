# 10.6 自注意力和位置编码

教材 PDF 第 426–431 页，正文第 408–413 页。第 6 页开始跟做。

## 01 当整条序列同时提供查询、键和值

第 10.5 节使用多组投影。自注意力令 Q、K、V 都从同一序列 X 得到，让每个词在更新自身表示时读其他词。Q、K、V 各自仍有参数。在跨注意力中查询来自目标序列，键和值来自源序列。两者区分首先看输入来源。

<!-- side -->

### 形状保持

(B,T,d) 序列经过 H 头注意力后通常仍为 (B,T,d)。每个头的权重为 (T,T)。编码器可以全读；因果解码器只开放当前和过去。

<!-- pagebreak -->

## 02 为什么要显式提供位置

无位置、无位置相关掩码时，任意重排序列，同时重排 Q/K/V，打分的两轴随之同样排列，softmax 和加权和按对应位置重排。因此自注意力具有排列等变性。固定位置的分类查询若只读同一袋词，很难区分词序。

程序交换序列位置，比较原输出重排与重排输入后的输出，双精度误差 1.11e−16。把位置向量留在原槽位、只重排词，最大差约 0.05262。在整段连同位置向量一起重排时，仍然满足对应的等变性。

<!-- side -->

### 顺序为什么不是从张量轴自动学到的

张量有时间轴，并不代表每个槽位会自动有不同的参数。Q/K/V 投影在位置共享。因果掩码同样会提供可见范围的信息。分析排列性质时要确认掩码条件。

<!-- pagebreak -->

## 03 正弦位置编码的公式

位置 p 的第 2i 维使用 sin(p/10000^(2i/d))，第 2i+1 维使用对应 cos。用与词嵌入同宽的向量相加。不同频率提供不同位置尺度。单组视作 (sin θ,cos θ)，固定偏移 r 就是在这个二维平面做角度固定的线性变换。

程序用加角公式重建整体移位一格后的向量，最大误差 1.11e−16。可学习绝对位置的替代方式是 nn.Embedding(最大长度,d)，每个位置索引对应一行参数。表外位置需要扩展或另设规则。

<!-- side -->

![不同频率的正弦位置编码](../../reports/ch10/figures/10_6_encoding.png)

热图横轴为特征维，纵轴是位置。相邻两列的频率相同。相加后词和位置信息共同进入投影。

<!-- pagebreak -->

## 04 顺序任务对照

人工任务中位置 0 固定是分类标记，两个特定词按不同顺序排列在后面四格，其余是干扰词。每个位置组合生成一对样本，词袋相同，标签相反。训练、验证、测试分别 512/128/128 条。批量 32，Adam 0.02，更新 180 次。无位置组准确率 50%，正弦组测试 100%，学习位置组 90.625%。

实验比较固定模型下利用顺序的能力。不同位置表初始化、任务与训练预算可能反转后两组排序。

<!-- side -->

![位置编码的合成顺序分类结果](../../reports/ch10/figures/10_6_order.png)

验证为 50%、100%、93.75%。学习表与输入都只覆盖长度 5。这个小实验没有外推到新长度。

<!-- pagebreak -->

## 05 序列计算方式怎样比较

设序列长 n、宽 d、卷积核 k。普通卷积主要代价 O(k n d²)，单层各位置可并行，堆叠方能扩大感受野。普通 RNN 约 O(n d²)，状态需顺序递推，首尾路径按 n 增长。全局自注意力的成对混合是 O(n²d)，投影另占 O(nd²)，每层位置可以并行。

全局自注意力使任意两位置一层相连，长序列却需处理大量成对分数。多层堆叠还会带来优化、尺度、内存和信息混合的约束，残差与规范化在下一节接入。

<!-- side -->

### 深层位置设计

可在输入加绝对编码，也可在每层评分加入相对位置。重复把相同编码直接叠加会改变尺度，应通过消融比较。训练长深模型时同时关注归一化、残差与位置外推。

<!-- pagebreak -->

## 06 跟做一 构造正弦位置向量

在项目根目录新建 `tmp/ch10_6_follow.py`，按页依次追加 Python 代码，每加一段运行一次。

用项目函数生出 4 个位置、8 个特征。

```python
import torch
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from lessons.ch10.attention import sinusoidal

pos = sinusoidal(torch.arange(4), 8)
print(pos.shape, pos[0].tolist())
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch10_6_follow.py
```

预期 (4,8)，索引 0 交替 0 和 1。加一个位置时第一轴增长，特征数保持不变。

<!-- pagebreak -->

## 07 跟做二 检查不加位置时的等变性

用固定种子使重排对照可以复现。

```python
from lessons.ch10.attention import MultiHead
torch.manual_seed(106)
attn = MultiHead(8, 2)
x = torch.randn(1, 4, 8)
order = torch.tensor([2, 0, 3, 1])
read = lambda value: attn(value, value, value)[0]
print(torch.allclose(read(x[:, order]), read(x)[:, order]))
```

<!-- side -->

预期 True。只重排一个张量会变成另一个操作。这里明确让同一序列承担 Q、K、V。

<!-- pagebreak -->

## 08 跟做三 固定位置后再换词

保持位置槽位不动，比较词重排与整个复合向量重排。

```python
changed = read(x[:, order] + pos)
reordered = read(x + pos)[:, order]
print(torch.allclose(changed, reordered))
print(torch.allclose(read((x + pos)[:, order]), reordered))
```

<!-- side -->

通常 False、True。第一项只移动词，第二项词和位置信息一起移动。

<!-- pagebreak -->

## 09 正式复现与练习

在项目根目录执行以下命令，或在 VS Code 选择本节任务。本节使用固定种子的人工数据。去掉 `--guided` 查看完整 JSON，重写正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch10/06_self_attention_positions.py --guided
& $py exercises/ch10/06_self_attention_positions.py
```

打开演示的 OrderModel，比较 learned 与 sine，试把更新次数从 180 提高到 240，记录各组同一验证集结果后恢复。

<!-- side -->

### 集中反馈

完成八处 TODO。结合教材两题画一个可学习位置表，说明堆深时可能遇到的优化和长序列复杂度问题。
