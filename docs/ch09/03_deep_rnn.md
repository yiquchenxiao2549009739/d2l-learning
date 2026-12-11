# 9.3 深度循环神经网络

覆盖 9.3.1–9.3.3 和四道教材题。教材 PDF 第 367–369 页，正文第 349–351 页。

## 01 将同一个时间步的处理加深

8.5 的单层 RNN 和 9.1、9.2 的单层门控网络已经能顺着时间传状态。在同一时刻，把下层的当前输出送给上层，让上层计算自己的状态，就得到深度循环网络。每层都保存自己的历史，参数也按层分别训练。模型可以让低层与高层学习不同的序列特征。

深度与序列长度是两个轴。T 步表示读了 T 个输入，L 层表示每步依次经过 L 个循环单元。增加 L 不会改变 T 个标签的数量，也不会自动扩大截断反传的时间跨度。反传需同时沿同层的时间边和同一步的层间边合并梯度。

<!-- side -->

### 覆盖与跟做

第 1–6 页讲原理和实测，第 7–11 页完成五段连续代码，第 12 页正式复现和综合练习。

### 从 GRU/LSTM 继续

把每格的单元替换成 GRU 或 LSTM，就能得到深层门控网络。变更单元和变更层数是两种实验。先建立同数据、同预算的对照，再读困惑度。

<!-- pagebreak -->

## 02 同一步的上下层怎样连接

定义 H_t^(0)=X_t。第 l 层先计算 H_t^(l)=tanh(H_t^(l−1) W_x^(l)+H_prev^(l) W_h^(l)+b^(l))。它的两个输入是本时刻下层状态和同层上一时刻状态。两层时，同一步必须先算第一层再算第二层，随后把两层新状态各自往右传。

采用行张量时，第一层的输入矩阵是 d×h，之后是 h×h；循环矩阵每层均为 h×h。权重跨时间共享，在层间独立。顶层状态经 H_t^(L) W_o+b_o 生成该步 logits，词表为 V 类时 W_o 是 h×V。

若每层使用 LSTM，还要为每层保留 C。C 沿本层时间轴传递。传到上一层作为同一步输入的是 H。对深层 LSTM 要同时沿着这两类 H 路径及本层 C 路径回传。

<!-- side -->

### 单步结构

```text
第一层：X_t + 上一步 H1 → 当前 H1
第二层：当前 H1 + 上一步 H2 → 当前 H2
读出层：当前 H2 → 下一个字符的 logits
```

箭头表达数据依赖，两项各自经权重映射后求和。读取下一时刻时留下 H1/H2；若是 LSTM，再留下 C1/C2。

<!-- pagebreak -->

## 03 API 的输出和初态如何对应

设时间优先批量输入为 (T,B,d)。`nn.RNN`、`nn.GRU` 返回顶层整个序列 (T,B,h)，以及所有层的末状态 (L,B,h)。`nn.LSTM` 额外返回 C，H/C 各为 (L,B,h)，作为同一个二元组给下一批。当前只研究单向结构，9.4 会加入方向维。

`batch_first=True` 将序列输入和输出换成批轴在前，初态和末态仍是层轴在前。构造模型时 `num_layers` 决定层数。`dropout` 施加在层间输出，最后一层之后不用它，只有一层时没有可施加的层间连接。本节训练所有对照均使用 dropout=0。

`manual_stack` 对循环层按时间、层次双重遍历。固定双精度输入 (5,2,4)、两个初态各 (2,3)，写出两层 tanh 递推；输出 (5,2,3)，末态 (2,2,3)。

<!-- side -->

### 如何看核对结果

手写与框架的输出和梯度最大差约 2.22e−16。梯度覆盖输入、初状态和循环参数。把输入分成 3 步与 2 步。携两层状态继续读。拼接结果与整段前向一致。

跨批训练时会在同样的接口上 detach。前向继续使用前批数值，反向在批边界停止。

<!-- pagebreak -->

## 04 用相同验证集比较层数和单元

复用 9.1 数据、词表、标签对齐和指标。为比较 10k 与 20k 前缀，固定验证字符区间 [20000,23000)，测试 [23000,26000)。这些区间与 9.1、9.2 不同。四组都用隐宽 64、CPU 单线程、Adam 0.008、阈值 1、B=32、T=35，240 次更新都处理 268,800 个目标。训练前缀从 0 开始，按配置截取。

| 结构与数据 | 参数 | 验证 PPL |
| --- | --- | --- |
| 两层 LSTM，10k | 59,164 | 8.515319 |
| 两层 GRU，10k | 44,828 | 11.411984 |
| 单层 LSTM，10k | 25,884 | 9.183486 |
| 两层 LSTM，20k | 59,164 | 7.681104 |

预先指定两层 LSTM 10k 读取测试，PPL 为 7.911876。生成样例来自相同前缀，输出中仍有重复片段。

<!-- side -->

![不同循环层数和前缀长度的验证困惑度](../../reports/ch09/figures/9_3_validation.png)

两层 GRU 本次 240 更新训练约 3.23 秒，两层 LSTM 10k 约 1.74 秒。训练 PPL 记录来自更新中的批次，验证使用冻结模型。这里的速度和 PPL 排序只对应此次配置。

<!-- pagebreak -->

## 05 训练长度越长会怎样

从 10k 到 20k，两层 LSTM 的验证 PPL 由 8.515319 降到 7.681104。更新预算固定，因此 10k 模型经历 30 轮，20k 经历 15 轮。较长前缀包含更多不同训练位置，较短前缀重复利用自己的位置更多次。比较固定轮数将改变更新预算，是另一类实验。

固定验证和测试边界十分重要。若把训练前缀向后延长并沿用原来的验证位置，训练会读到验证文字。这里先留出后段再固定前缀范围。只能根据结果描述当前数据和预算内的变化，无法由两点推得最低可达 PPL。

参数量也能从形状重建。第二层 LSTM 多四组输入映射、四组循环映射，以及每组两个偏置，新增 4×(64×64+64×64+2×64)=33,280。顶层读出始终是一组 h×V 与偏置。

<!-- side -->

### 自己做一档中间对照

在 `lessons/ch09/03_deep_rnn.py` 的 `experiment` 中把 20k 那组末个长度改为 15000，其他配置保持相同。去掉 `--record` 后执行。报告验证 PPL 和轮数，模型命名可以一起改成 15k 便于区分。

<!-- pagebreak -->

## 06 多作者文本怎样合并

目标若覆盖多个作者，混合能增加模式和主题覆盖；若只预测某作者，混合可能把概率分给不适合该作者的写法。应按文档先分训练和留出，避免同一文档跨集合；分来源报告指标，混合比例由验证确定。模型输入可以编码作者信息，也要考虑测试时作者是否可知。

`mixture` 构造两个来源的合成字符文档，用加一平滑的相邻字符模型说明取舍。两组训练长度都是 128 字符，四篇各 32 字，计数只在每篇内部，共 124 条转移。字符表固定为 4。

| 训练来源 | A 留出 PPL | B 留出 PPL |
| --- | --- | --- |
| 仅 A | 1.5033 | 10.0356 |
| A/B 各半 | 2.1767 | 1.6923 |

<!-- side -->

![单来源训练与混合训练的分来源困惑度](../../reports/ch09/figures/9_3_mixture.png)

这组人工数据把两种模式的差异放大来便于核对。实际多作者实验还应控制清洗、长度、词表与总训练预算，逐来源检查是否牺牲主要目标。训练批次不得把独立文档无条件接成一条连续状态。

<!-- pagebreak -->

## 07 跟做一：计算一个时间步

在项目根目录新建 `tmp/deep_rnn_follow.py`，逐页追加五段 Python。先用两个标量状态手算一个格。这里把偏置设为 0。

```python
import torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(93)
x = torch.tensor(1.0)
h1_old = torch.tensor(0.2)
h2_old = torch.tensor(-0.1)
h1 = (0.5 * x + 0.3 * h1_old).tanh()
h2 = (0.8 * h1 + 0.4 * h2_old).tanh()
print(float(h1), float(h2))
```

<!-- side -->

### 运行与改动

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/deep_rnn_follow.py
```

预期约 0.508 与 0.351。只改变 h2_old 为 0，h1 不变而 h2 变大。下层没用上层状态，所以上层的旧状态只影响本层及随后的计算。

<!-- pagebreak -->

## 08 跟做二：带状态跨两段

建立输入宽度 4、隐宽 3、两层的普通 RNN。前 3 步和后 2 步依次运行，比较全部状态输出。

```python
x = torch.randn(5, 2, 4)
core = nn.RNN(4, 3, num_layers=2)
initial = torch.zeros(2, 2, 3)
all_y, final = core(x, initial)
first, carry = core(x[:3], initial)
last, split_final = core(x[3:], carry)
print(all_y.shape, final.shape)
print(torch.allclose(all_y, torch.cat([first, last])))
print(torch.allclose(final, split_final))
```

<!-- side -->

### 预期与定位

输出形状 (5,2,3)，末态形状 (2,2,3)，两项比较为 True。将第二段的 carry 换回 initial，通常输出不同。T 在序列首轴，L 在状态首轴。

<!-- pagebreak -->

## 09 跟做三：手写两层一格

取上页模型的权重和初态。第一层的输入为原始 x[0]，第二层的输入为刚算出的 h。使用 `getattr` 按名称读取层内参数。

```python
frame = x[0]
next_states = []
for layer in range(2):
    w_x = getattr(core, f"weight_ih_l{layer}")
    w_h = getattr(core, f"weight_hh_l{layer}")
    b_x = getattr(core, f"bias_ih_l{layer}")
    b_h = getattr(core, f"bias_hh_l{layer}")
    h0 = initial[layer]
    frame = (frame @ w_x.T + h0 @ w_h.T + b_x + b_h).tanh()
    next_states.append(frame)
first_y, first_end = core(x[:1], initial)
print(torch.allclose(frame, first_y[0]))
print(torch.allclose(torch.stack(next_states), first_end))
```

<!-- side -->

### 预期与改动

两项为 True。将 initial 改为随机值时，框架与手写仍应通过相同的比较。编写整段时，每一步保存新状态，在下个时间步用对应的层重新取出。

<!-- pagebreak -->

## 10 跟做四：换成深层 LSTM

输入保持 (5,2,4)。初始化不同的 H 和 C，随后检查末态和读出首轴。语言模型读出将时间和批量合并。

```python
lstm = nn.LSTM(4, 3, num_layers=2)
h0 = torch.zeros(2, 2, 3)
c0 = torch.ones_like(h0)
series, (h_end, c_end) = lstm(x, (h0, c0))
head = nn.Linear(3, 4)
logits = head(series.flatten(0, 1))
assert torch.allclose(series[-1], h_end[-1])
print(logits.shape, h_end.shape, c_end.shape)
```

<!-- side -->

### 预期与排错

logits 为 (10,4)，H/C 各 (2,2,3)。`series[-1]` 取最后时间步，`h_end[-1]` 取顶层末状态。只给一个状态会缺少记忆元。把 c0 改成零，再比较前向结果。

<!-- pagebreak -->

## 11 跟做五：保持文档边界

用两篇长度为 3 的短文验证转移计数。仿照本节合成实验，每篇内部构造成对字符。

```python
from collections import Counter

docs = ["aba", "cdb"]
separate = Counter()
for doc in docs:
    separate.update(zip(doc, doc[1:]))
joined = "".join(docs)
merged = Counter(zip(joined, joined[1:]))
print(separate)
print(merged - separate)
```

<!-- side -->

### 预期与试改

分篇时有 (a,b)、(b,a)、(c,d)、(d,b) 各一次。直接连接多出 (a,c) 一次。交换文档顺序，分篇计数一致，多出的伪转移改变为 (b,a) 的一次。正式循环模型也要相应地处理文档和状态边界。

<!-- pagebreak -->

## 12 正式复现与综合练习

在项目根目录运行或选择 VS Code 本节任务。首次缺语料时加 `--download`，`--quick` 只检查短流程。省掉 `--guided` 可查看深度核对及文档混合的详细 JSON。想写入正式记录时才加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch09/03_deep_rnn.py --guided
& $py exercises/ch09/03_deep_rnn.py
```

先复核验证集边界和四组更新数，再试 15k，记录层数、前缀区间、轮数、训练秒数与 PPL。查看训练 PPL 与留出 PPL，分别回答是否拟合训练材料及能否迁移到留出文本。

<!-- side -->

### 做完带回三项

- 八处 TODO，解释 `(T,B,h)` 与 `(L,B,h)` 哪些轴含义不同。
- 教材四题的对照，说明什么条件下增加数据与增加层数可以公平比较。
- 两种混合比例的分来源结果，解释如何处理文档边界。

下一节 9.4 双向循环神经网络从教材 PDF 第 370 页、正文第 352 页开始。
