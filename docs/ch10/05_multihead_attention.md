# 10.5 多头注意力

教材 PDF 第 422–426 页，正文第 404–408 页。第 5 页开始跟做。

## 01 同一词可以从多个角度读取

单头注意力对每个查询只产生一条键分布。在翻译中，同一个词可能同时需要附近短语和更远的主语。多头注意力让不同的投影组各自计算一次，最终合并不同子空间中的读取结果。它可以学习不同模式，训练并不保证每个头有特定语法职责。

<!-- side -->

### 与 10.4 的关系

此前的动态上下文用一组评分。现在使用多个 Q/K/V 投影，让每次查询有多份分布。Transformer 会在源自注意力、目标自注意力与跨注意力里都用多头。

<!-- pagebreak -->

## 02 拆头、计算，再拼回

常见设计固定模型宽 d，设 H 个头，每头宽 d_h=d/H。把投影后的序列从 (B,T,d) reshape 成 (B,T,H,d_h)，再转成 (B,H,T,d_h)。每头计算 QK 转置除 √d_h，并用自己的权重乘 V。结果转回 (B,T,H,d_h)，拼到 d 维，用输出线性层混合。

在同 d 的设计下，Q/K/V/O 四个矩阵都保持 d×d。仅增加头数会降低每头宽度，投影参数数目不变。显式权重张量却从 (B,1,Q,K) 增至 (B,H,Q,K)。

<!-- side -->

![三个注意力头的独立权重](../../reports/ch10/figures/10_5_heads.png)

双精度小例 d=12、H=3、Q=3、K=5。复制手写权重到框架后核对输出和各头权重，本例一致。输出 (2,3,12)，权重 (2,3,3,5)。

<!-- pagebreak -->

## 03 学习两份位置检索

为人工输入的四个位置提供位置 one-hot 与两个随机载荷。单个查询应分别取位置 0 的第一载荷、位置 2 的第二载荷。固定 d=16、各 1,138 参数，1/2/4 头各 200 步，训练 1,024 条、验证和测试各 256 条。

1、2、4 头末次验证 MSE 约 0.07093、3.82e−6、4.50e−5。预先指定两头模型测试 MSE≈3.12e−6。两头的平均权重分别聚在位置 2 和位置 0。本数据特意让同一查询需要读两个不同位置。

<!-- side -->

![两头分别关注两个键位置](../../reports/ch10/figures/10_5_retrieval.png)

热图显示学习后对验证样本平均。看单条样本时还应检查该条输入和实际输出。

<!-- pagebreak -->

## 04 怎样用消融衡量头的重要性

冻结已训练模型，逐次将一个头在拼接前置零，使用同一验证集评估。两头主模型置零索引 0 后 MSE≈0.59252，置零索引 1 后约 0.51088，对照完整的 3.82e−6。当前任务两头都贡献主要信息。

真正提速要在推断中移除相应计算，重写 Q/K/V 投影的行和输出投影的列，或选择支持结构剪枝的实现。乘零仍会执行原计算，需要另外测量真实缩减模型的延迟并验证质量。

<!-- side -->

### 剪枝实验的变量

一次只处理一个头，先在验证比较损失变化，再决定剪枝候选。若多个头互相替代，还要测试联合剪枝。消融失分与真实硬件提速是两个指标。

<!-- pagebreak -->

## 05 跟做一 拆分批量内的头

在项目根目录新建 `tmp/ch10_5_follow.py`，按页依次追加 Python 代码，每加一段运行一次。

先用编号张量确认 permute 后每个头对应的特征段。

```python
import torch
x = torch.arange(24).reshape(1, 3, 8)
split = x.reshape(1, 3, 2, 4).transpose(1, 2)
print(split.shape, split[0, 1, 0].tolist())
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch10_5_follow.py
```

预期 (1,2,3,4)，头 1 的第一个位置为 [4,5,6,7]。改成 4 头、每头宽 2，头 1 同位置变成 [2,3]。继续前恢复。

<!-- pagebreak -->

## 06 跟做二 验证拼接是逆操作

转回布局以后，再合并头和每头特征。

```python
merged = split.transpose(1, 2).reshape(1, 3, 8)
print(torch.equal(x, merged))
```

<!-- side -->

True。少做一次转置仍可得到同形状，元素位置却会错。打印原始编号很容易发现这种错。

<!-- pagebreak -->

## 07 跟做三 显式保留逐头权重

在项目实现中执行一个 2 头自注意力小例。

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from lessons.ch10.attention import MultiHead
torch.manual_seed(105)
block = MultiHead(8, 2)
a = x.float() / 10
y, per_head = block(a, a, a)
print(y.shape, per_head.shape)
print(per_head.sum(-1).round(decimals=4).tolist())
```

<!-- side -->

输出 (1,3,8)，权重 (1,2,3,3)，逐行和 1。若沿头轴平均会丢掉头之间的差异。

<!-- pagebreak -->

## 08 正式复现与练习

在项目根目录执行以下命令，或在 VS Code 选择本节任务。本节使用固定种子的人工数据。去掉 `--guided` 查看完整 JSON，重写正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch10/05_multihead_attention.py --guided
& $py exercises/ch10/05_multihead_attention.py
```

打开演示的 heads 配置试 8 头，要求 width 仍可整除。只比较验证 MSE，并记录每头宽度与全部参数数。

<!-- side -->

### 集中反馈

完成八处 TODO，教材两题分别提交逐头热图解释和剪枝对照设计。明确零输出消融和真实裁剪的区别。
