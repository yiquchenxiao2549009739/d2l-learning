# 10.7 Transformer

教材 PDF 第 431–443 页，正文第 413–425 页。第 8 页开始跟做。

## 01 用多头注意力替换循环计算

9.7 和 10.4 已用一个编码器和一个自回归解码器实现翻译。Transformer 保留这个因子分解，将沿时间递推改为注意力。编码器产生每个源位置的表示。目标解码器先看自己的前缀，再从源表示读取相关内容，最后输出下一个词。

<!-- side -->

### 本节架构

位置编码在输入层与词嵌入相加。编码器堆叠自注意力与逐位置前馈。解码器堆叠因果自注意力、跨注意力与逐位置前馈。每个子层均接残差和 LayerNorm。

<!-- pagebreak -->

## 02 前馈与残差分别解决什么

注意力负责跨位置混合。前馈网络则用同一个 MLP 独立处理每个位置，例如 64→128→64，中间用 ReLU。它增加非线性处理能力，位置数量保持不变。残差将旧表示与子层更新相加，要求最后维一致。

教材式的后规范化为 LN(x+Dropout(f(x)))。LayerNorm 沿单个词位置的 d 个特征归一化，学习缩放与偏置；BatchNorm 对同通道在样本等轴上统计，作用范围不同。深模型也常用前规范化，此处沿用教材后规范化。

<!-- side -->

### 形状速查

编码器、解码器的子层输入/输出都是 (B,T,64)。跨注意力的目标查询长 T，源键长 S。头数 4，每头 16。最后的 Linear 将 64 维映射到词表 2082 维。

<!-- pagebreak -->

## 03 三张掩码在不同位置起作用

编码器自注意力允许每个查询读源中有效键。解码器自注意力只在 k≤q 时可读，教师并行训练时也必须挡住未来。跨注意力的查询来自目标，键和值来自编码端，沿源方向挡 PAD。目标损失仍按第 9 章过滤目标 PAD。

本实验右填充目标，各个有效查询之前没有 PAD；有效目标的自注意力因此只需因果掩码。若采用左填充或有效序列中间有洞，还需要合并目标键的有效掩码。

<!-- side -->

![因果与跨注意力权重](../../reports/ch10/figures/10_7_masks.png)

未来目标位置和源填充处的权重严格为 0。程序还改变目标后半段，前四步 logits 在容差内不变。

<!-- pagebreak -->

## 04 逐词生成为什么缓存 K/V

训练知道真实前缀，可以把整段送入有因果掩码的解码器。推断只新得到一个词，旧位置的投影不会因未来而改变。程序每层保存历史自注意力 K/V，逐步附加新投影。源端跨注意力的 K/V 每层预先算一次。位置编码通过偏移使用新词的真实位置。

对同一教师序列，整段、1 步续传和 4/6 步分块结果在容差内相同。整段与逐词的 logits 最大差 4.77e−6。10 步固定前缀的本机解码对照为缓存约 6.41 ms、逐步整段重算约 7.75 ms，编码与取词不计入。

<!-- side -->

### 缓存的收益和空间代价

每步仍要让新查询访问此前的键。缓存节约旧位置的投影与子层计算，增加每层持久存储。简单 cat 仍会复制缓存；生产实现可预分配或分块管理。

<!-- pagebreak -->

## 05 同预算训练三个深度

在相同英法短句上比较编码器和解码器各 1、2、3 层。其余设置一致，宽 64，4 头，FFN 128，Dropout 0.1，Adam 0.003，批量 64，各 320 次更新。预先指定双层模型读取测试。验证 PPL 用 512 句，句均 BLEU-2 用固定 128 句。

| 两侧各自层数 | 验证 PPL | 句均 BLEU-2 | 训练秒 |
| --- | --- | --- | --- |
| 1 | 12.4872 | 0.1602 | 7.84 |
| 2 | 10.3991 | 0.1999 | 11.17 |
| 3 | 10.2420 | 0.1769 | 14.49 |

<!-- side -->

![三种深度的验证指标](../../reports/ch10/figures/10_7_depth.png)

双层测试 PPL 10.3970，512 句 BLEU-2 均值 0.1643、完全匹配 2/512。三层的教师前缀评分更低，生成分数没有同步提高。

<!-- pagebreak -->

## 06 长序列和评分函数如何影响效率

全局注意力在 T×S 成对计算。在 Q、K、V 已投影时，点积可用高效批量矩阵乘法；加性方法还形成包含隐维的逐对交互。CPU 小测 B=8、4 头、Q=K=24、头宽 16，点积约 0.10 ms、加性约 0.58 ms，是同形状的内核测量。

长序列下，精确分块注意力降低临时权重的内存读写，通常仍做二次量级交互。窗口、稀疏、低秩等改变可见集合或近似方式，要验证任务效果。自回归时 KV 缓存减少重算，但长度越大持久状态越多。

<!-- side -->

### 测不同算法要对齐边界

同时记录设备、数据类型、序列长度、批量、输出误差与峰值内存。短 CPU 对照只说明本实现。只记录吞吐无法判断效果差来自注意力规则还是训练预算。

<!-- pagebreak -->

## 07 从翻译架构延伸到语言和图像

自回归语言模型只需要因果解码器，移除翻译的跨注意力并继续做下一个词预测。编码器式双向模型可做掩码填词与理解。编码器–解码器适用于有独立源输入和自回归输出的条件生成。

图像分类可将图像切为固定小块，每块展平并投影成词元，加位置后用 Transformer 编码，汇聚分类标记或做均值池化。本机用 8×8 RGB 图切四个 4×4 块，得到 (1,4,48)。

<!-- side -->

### 章节接力

从检索提示到自注意力、位置，再到翻译模型；训练始终依赖损失、梯度与优化器。第 11 章继续研究如何求解训练目标以及为何训练损失与泛化不同。

<!-- pagebreak -->

## 08 跟做一 逐位置换特征

在项目根目录新建 `tmp/ch10_7_follow.py`，按页依次追加 Python 代码，每加一段运行一次。

先建立手写逐位置前馈和 LayerNorm，核对没有混合时间轴。

```python
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
torch.manual_seed(107)
x = torch.randn(2, 4, 8)
ff = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8))
norm = nn.LayerNorm(8)
y = norm(x + ff(x))
print(y.shape, round(float(y.mean(-1).abs().max()), 6))
print(torch.allclose(ff(x)[:, 0], ff(x[:, 0])))
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch10_7_follow.py
```

预期 (2,4,8)、均值最大误差近 0，最后 True。交换前馈层之前的词序应对应交换输出。

<!-- pagebreak -->

## 09 跟做二 显示因果遮蔽

将 4 个位置能读取的键写成矩阵。

```python
from lessons.ch10.attention import causal_mask
p = torch.arange(4)
allow = causal_mask(p, p)
print(allow.int().tolist())
```

<!-- side -->

每行可读键数量为 1/2/3/4。位置 1 只能读键 0 和 1。改成严格小于会让位置 0 变为空行，改变模型定义。

<!-- pagebreak -->

## 10 跟做三 对齐整段和 KV 缓存

用未训练的小 Transformer，对同一目标前缀分两次解码。

```python
from importlib import import_module
module = import_module("lessons.ch10.07_transformer")
net = module.Transformer(module.Config(12, 13, layers=1, width=8, ff=16))
net.eval()
src, length = torch.tensor([[4, 3, 1]]), torch.tensor([2])
tokens = torch.tensor([[2, 5, 6]])
state = net.start(src, length)
all_scores, _ = net.decoder(tokens, state)
head, after = net.decoder(tokens[:, :1], state)
tail, final = net.decoder(tokens[:, 1:], after)
print(torch.allclose(torch.cat((head, tail), 1), all_scores, atol=1e-6))
print(final.seen, final.cache[0][0].shape)
```

<!-- side -->

预期 True、3、(1,4,3,2)。将第二段状态重新设为 state，就同时丢失历史键和正确位置偏移。

<!-- pagebreak -->

## 11 跟做四 把图像变成词元

不用卷积提特征时，先展开四个非重叠块，再加一个共享线性投影。

```python
image = torch.arange(192.).reshape(1, 3, 8, 8)
patches = torch.nn.functional.unfold(image, 4, stride=4).transpose(1, 2)
tokens = nn.Linear(48, 8)(patches)
print(patches.shape, tokens.shape)
```

<!-- side -->

预期 (1,4,48) 与 (1,4,8)。若把切块边长改为 2，块数变为 16，单块宽度变为 12，同步修改线性层。

<!-- pagebreak -->

## 12 正式复现与练习

在项目根目录执行以下命令，或在 VS Code 选择本节任务。英法数据缺失时在演示命令加 `--download`。去掉 `--guided` 查看完整 JSON，重写正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch10/07_transformer.py --guided
& $py exercises/ch10/07_transformer.py
```

打开演示的 cases，只改变双层模型学习率，例如 0.003 改为 0.002，保持预算和词表相同。记录验证 PPL、BLEU-2 和耗时后恢复。

<!-- side -->

### 集中反馈

完成八处 TODO，并对照教材六题解释深度、加性替换、语言建模、长序列、运行效率和图像分类。第 11 章导读与 11.1 优化和深度学习从教材 PDF 445、正文 427 开始。
