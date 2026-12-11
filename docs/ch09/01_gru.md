# 9.1 门控循环单元（GRU）

覆盖第 9 章导读和 9.1.1–9.1.3、四道教材题。教材 PDF 第 353–360 页，正文第 335–342 页。

## 01 从时间链到门控

第 8 章用循环状态把不同时间的输入串在一起。8.7 展开计算图后，每跨一步回传梯度就要乘一个局部雅可比。普通 RNN 的状态经过循环矩阵和 tanh，反复相乘可能迅速缩小或放大早期信号。裁剪只能限制爆炸时的更新，截断则限制回传长度。

GRU 给状态增加一条按坐标保留旧值的路径。当前字符、当前存储的历史一起决定两个门。重置门 R 决定构造候选时读多少旧状态，更新门 Z 决定最终保留多少旧状态。训练用梯度学习门值，每个样本、时间和坐标都可以不同。

第 9 章沿着这条线继续。9.2 给长期记忆单独设置 C，9.3 把循环层叠起来，后续再讨论双向信息和序列到序列模型。

<!-- side -->

### 读图时问两个问题

- 构造新内容时，需要参考哪些历史？
- 计算出新内容后，有多少直接写入状态？

两道问题分别对应 R 和 Z。先分辨这两个位置，再看 PyTorch 的矩阵布局。

### 实验路线

第 1–6 页读原理与实测，第 7–11 页依次运行五段代码，第 12 页复现与做练习。

<!-- pagebreak -->

## 02 先算门，再构造候选

沿用 8.5 的行张量。X_t 为 (B,d)，H_prev 为 (B,h)。两个门都用两条仿射映射相加再过 sigmoid。例如 R=σ(X_t W_xr+H_prev W_hr+b_r)，Z 用自己的矩阵和偏置做同类计算。门为 (B,h)，每格在 0 与 1 之间。

教材候选 N=tanh(X_t W_xn+(R⊙H_prev)W_hn+b_n)。符号 ⊙ 表示对应元素相乘。若某个 R 坐标接近 0，旧状态该坐标几乎不参与后面的矩阵混合。R 接近 1 时，该坐标可以充分影响候选。

候选与隐状态形状相同。权重跨时间共享，各个门与候选各自使用参数。对同一字符，改变 H_prev 可以改变 R 和 Z，因此单靠字符值无法判断门的开关。

<!-- side -->

### 从尺寸检查矩阵乘法

| 对象 | 形状 |
| --- | --- |
| 输入端每组矩阵 | d × h |
| 循环端每组矩阵 | h × h |
| 门、候选、当前状态 | B × h |
| 读出矩阵 | h × V |

PyTorch 的 Linear 把权重存成 (输出,输入)，用行张量手写时要转置。

<!-- pagebreak -->

## 03 新旧状态怎样合并

H_t=Z⊙H_prev+(1−Z)⊙N。比如旧值 0.6，候选 −0.25，Z=0.8 时，新值为 0.43。Z 越大越偏向旧值，Z=1 的极限直接复制。Z=0 的极限完全采用候选。R 即使为 0，只要 Z 接近 1，旧状态仍能沿复制支路留下。

固定 Z 和 N 来观察直接路径。单坐标的局部导数是 z，20 步固定 z 后的直接梯度是 z 的 20 次方。实际总导数还包含 Z 和 N 随 H_prev 变化的分支。这条支路有助于保留信息。模型仍可能出现梯度消失或爆炸。

若只需要把 t′ 的输入一直带到更晚，t′ 令 R 和 Z 接近 0，候选主要由当前输入决定。随后令 Z 接近 1，R 的值对理想复制无影响。在 t′ 以前，若写入时完全隔离旧状态，更早的门值允许任意。精确的 0 和 1 是 sigmoid 的极限。

<!-- side -->

![固定更新门经过 20 步后的直接梯度](../../reports/ch09/figures/9_1_memory.png)

固定候选 −0.25、初态 0.6。z 为 0.8、0.95、1 时，直接梯度分别约 0.01153、0.35849、1。图用对数轴显示小值。

<!-- pagebreak -->

## 04 两种重置位置为何不同

教材先乘门再用循环矩阵。PyTorch 按 r,z,n 打包，候选的循环项为 R⊙(H_prev W_hn+b_hn)，即先映射再乘门，循环偏置也进入门内。输入项 X_t W_xn+b_xn 在门外。实现采用这个形式时，可以直接把三个循环仿射项合并计算。

取 H=(1,2)，R=(0,1)，行权重两行为 (1,2)、(3,4)。教材顺序在混合前切掉坐标 1，得到 (6,8)。PyTorch 顺序先得到 (7,10)，再切输出坐标 1，得到 (0,10)。矩阵能跨坐标混合，逐元素门通常不能与它交换。

`GRULoop` 同时支持两种公式。给手写 PyTorch 版本复制内置权重后，双精度 logits 最大差约 5.55e−17，末状态也通过容差检查。在完全相同的参数和输入下切回教材顺序，logits 最大差约 0.12305。

<!-- side -->

### 对齐检查的顺序

1. 复制输入矩阵、循环矩阵、两组偏置及读出层。
2. 对齐门顺序、初态和行列方向。
3. 对比完整输出与末状态。
4. 最后只改变门乘法位置，观察反例。

小反例无需训练。若数值核对失败，优先检查 `chunk(3, dim=-1)` 的分组和转置。

<!-- pagebreak -->

## 05 从递推走到字符训练

沿用 8.5 的《时间机器》清洗文本和全语料字符表 V=28。训练、验证和测试分别取连续的 10,000、3,000、3,000 字符，位置从 0 起算。这个实验固定字符表，留出集用来衡量后续字符预测。严格评估新字符时，应从训练集构词表并显式处理未知项。

每批索引 (B,T) 先转成 (T,B,V) 的 one-hot。循环层在各步输出状态，经线性读出得到 (T×B,V)。标签也先转置再展平。交叉熵对下一个真实字符计分，困惑度 PPL=exp(平均负对数似然)，越低表示为正确字符分配的概率整体越高。

顺序批之间传值并分离计算图，换轮重新初始化。正式模型用 CPU 单线程、B=32、T=35、h=64、Adam 学习率 0.008、全局范数阈值 1。240 步处理 268,800 个训练标签。验证从零态连续读入真实字符，共计 2,999 个预测。生成则先读真前缀，再回送自己的预测。

<!-- side -->

![三种循环单元的验证困惑度](../../reports/ch09/figures/9_1_training.png)

240 步验证 PPL。普通 RNN 8.414296，内置 GRU 7.549609，教材 GRU 7.944335。事先指定的内置 GRU 测试 PPL 8.545532。随机种子、数据、隐宽和预算固定，参数量分别为 7,836、19,868、19,868。

<!-- pagebreak -->

## 06 改一个因素后怎样读结果

| 120 步对照 | 验证 PPL |
| --- | --- |
| 教材 GRU 完整 | 7.566436 |
| 固定 R=1，保留 Z | 8.113132 |
| 直接用候选，保留 R | 7.566457 |
| 内置 GRU，T=35 | 7.688078 |
| 内置 GRU，T=20 | 7.921625 |

近似一样的两项只反映当前语料和预算。两种消融保留声明的参数张量，门被旁路后相应部分不再产生有效训练信号。短窗口组 76,800 个标签，长窗口组 134,400 个，等更新数同时改变了截断跨度和标签数。

240 步本次循环计时约为 RNN 0.75 秒、内置 GRU 1.80 秒、教材 GRU 2.33 秒。计时含加载批次、反传、裁剪和更新，评估另计。跨机和重复运行会波动。

<!-- side -->

### 为什么还要看生成串

相同前缀 `time traveller`，内置 GRU 反复生成 `and the time traveller`，普通 RNN 接出 `and the promen...`。PPL 用真历史评分，贪心生成用自己的历史。分数下降仍可能伴随循环复读。

从 JSON 的 `generation`、`trace` 和 `training_seconds` 一起记录观察。优化目标、样例观感、耗时分别看。

<!-- pagebreak -->

## 07 跟做一：门值与状态

在项目根目录新建本地跟做文件 `tmp/gru_follow.py`，把本页和后四页的 Python 代码顺序追加。每加一页运行一次。前面五段用人工数据，可以独立动手核对。

```python
import torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(91)
h = torch.tensor([0.6, -0.4])
candidate = torch.tensor([-0.25, 0.5])
z = torch.tensor([0.8, 0.2])
mixed = z * h + (1 - z) * candidate
print(mixed.tolist())
```

<!-- side -->

### 运行和预期

PowerShell 中执行

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/gru_follow.py
```

预期约 [0.43, 0.32]。之后把 z 的第二格从 0.2 改成 1，第二格应该等于旧状态 −0.4。用同形状张量做 `*` 是逐元素乘法。跟做结束前恢复 z。

<!-- pagebreak -->

## 08 跟做二：移动重置门

把下面一段接在文件末尾。先在纸上算两个矩阵乘法，确认输出坐标怎么混合，再运行。

```python
old = torch.tensor([1.0, 2.0])
reset = torch.tensor([0.0, 1.0])
weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
before = (reset * old) @ weight
after = reset * (old @ weight)
print(before.tolist(), after.tolist())
```

<!-- side -->

### 预期与核对

分别为 [6.0, 8.0] 与 [0.0, 10.0]。把 weight 换成二维单位矩阵，两种输出都应成 [0.0, 2.0]。这表明逐坐标映射可以与这个门交换。下一段用的是独立的新变量。

<!-- pagebreak -->

## 09 跟做三：拆出内置门

这里用一条序列、一个时间步、输入 2 维、状态 3 维。用 PyTorch 自己的打包权重计算三个门组，再用 `allclose` 核对。

```python
core = nn.GRU(2, 3)
x = torch.tensor([[0.2, -0.1]])
h0 = torch.tensor([[0.1, 0.3, -0.2]])
a = x @ core.weight_ih_l0.T + core.bias_ih_l0
b = h0 @ core.weight_hh_l0.T + core.bias_hh_l0
ar, az, an = a.chunk(3, dim=-1)
br, bz, bn = b.chunk(3, dim=-1)
r = (ar + br).sigmoid()
z = (az + bz).sigmoid()
n = (an + r * bn).tanh()
our_h = z * h0 + (1 - z) * n
ys, hs = core(x.unsqueeze(0), h0.unsqueeze(0))
print(ys.shape, torch.allclose(our_h, hs[0]))
```

<!-- side -->

### 预期与定位

输出 `torch.Size([1, 1, 3]) True`。`unsqueeze(0)` 增加一个长度为 1 的轴。输入首轴是时间，初态首轴是层数。这两个轴在这里恰好同长。

把候选改成 `(an + bn).tanh()`，再运行做反例，随后恢复。

<!-- pagebreak -->

## 10 跟做四：测直接梯度

将更新门与候选当成固定值，让自动求导沿着状态链验证单一支路。保留变量 `origin` 供反传查询。

```python
origin = torch.tensor(0.6, dtype=torch.float64,
                      requires_grad=True)
state = origin
keep = 0.95
for _ in range(20):
    state = keep * state + (1 - keep) * (-0.25)
gradient, = torch.autograd.grad(state, origin)
print(float(gradient), keep ** 20)
```

<!-- side -->

### 预期与改动

两值约为 0.358486。改成 0.2，预期约 1.048576e−14。逗号把 `autograd.grad` 返回的单元素元组拆开。用 `keep=1.0` 可核对理想复制时梯度仍为 1。

<!-- pagebreak -->

## 11 跟做五：对齐下一字符

给每个输入配一个右移的目标。读出层逐格给出对 V 个候选字符的分数。

```python
ids = torch.tensor([[0, 1, 2, 0], [2, 0, 1, 2]])
x_ids, y_ids = ids[:, :-1], ids[:, 1:]
xhot = nn.functional.one_hot(x_ids.T, 3).float()
sequence, _ = nn.GRU(3, 4)(xhot)
logits = nn.Linear(4, 3)(sequence.flatten(0, 1))
targets = y_ids.T.reshape(-1)
loss = nn.functional.cross_entropy(logits, targets)
loss.backward()
print(logits.shape, targets.tolist())
```

<!-- side -->

### 预期与常见错误

logits 形状 (6,3)，标签顺序 [1,0,2,1,0,2]。漏掉标签转置通常不改变最后形状，却会让预测与错误的目标相配。分别打印原始两行和展平值核对。交叉熵直接收 logits，无需提前 softmax。

<!-- pagebreak -->

## 12 正式复现与综合练习

用 VS Code 运行“9.1 门控循环单元（GRU）：完整演示”，或在项目根目录运行以下命令。默认沿用本地语料，缺少时加 `--download`。用 `--quick` 可缩短训练预算。需要完整 JSON 时去掉 `--guided`，重写记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch09/01_gru.py --guided
& $py exercises/ch09/01_gru.py
```

对照第 5–6 页的 PPL、生成和训练秒数。要试学习率，打开 `lessons/ch09/01_gru.py`，只改 `experiment` 的 `gru_120` 行最后一个数字，再跑相同命令。先保留原值 0.008 的记录，比较后恢复。

<!-- side -->

### 做完带回三项

- `exercises/ch09/01_gru.py` 的八处 TODO。先走通教材顺序，再用本节反例核对门位置。
- 解释 隔离写入 的 t′ 前、t′、t′ 后三个阶段，并用任意 t′ 后候选演示理想复制。
- 用教材第 360 页四题整理一张对照表。报告运行时间、验证 PPL、生成前缀、标签数及一个局限。

下一节 9.2 衔接门控记忆元，起自教材 PDF 第 360 页、正文第 342 页。
