# 9.2 长短期记忆网络（LSTM）

覆盖 9.2.1–9.2.3 和五道教材题。教材 PDF 第 360–367 页，正文第 342–349 页。

## 01 从一个状态走到两个状态

9.1 的 GRU 用同一个 H 保存状态、算下一组门并提供读出。LSTM 单独维护记忆 C 和对外暴露的隐状态 H。这样模型可以让 C 继续往前传，同时通过输出门控制当前步有多少内容能进入 H。循环层下一步同时需要 H 和 C。

理解这个分工后，可以把 LSTM 看成三个操作。先决定留下多少旧记忆，再写入多少候选内容，最后从新记忆读取。当前输入 X_t 和上个隐状态 H_prev 参与这三个决定。标准 PyTorch LSTM 的门没有直接连接 C 的额外权重。

<!-- side -->

### 连接已学内容

8.7 提出的难点是梯度跨时间连续相乘。GRU 的复制支路和 LSTM 的记忆支路都增加可学习的保留系数。本节先跟踪 C 的支路，再核对 H 和 C 对实际程序的影响。

### 阅读顺序

第 1–7 页是原理、实测与应用。第 8–12 页依次完成五段跟做，第 13 页集中复现与作答。

<!-- pagebreak -->

## 02 遗忘、写入和读取

PyTorch 把四组仿射输出打包为 i,f,g,o，按最后一轴拆成四个 h 宽的块。I=σ(i) 管本步写入，F=σ(f) 管旧值保留，G=tanh(g) 是候选记忆，O=σ(o) 管读取。每组都由 X_t 和 H_prev 的映射相加得到。

记忆更新为 C_t=F⊙C_prev+I⊙G，读出为 H_t=O⊙tanh(C_t)。这里 F 与 I 可以同时很大。取旧 C=2，F=0.9，I=0.8，G=0.5，可得新 C=2.2。若 O=0.25，H 约为 0.244。将 O 调小会削弱当下输出，C 在该步的值保持相同。

GRU 的新旧权重是 Z 和 1−Z，合计为 1。LSTM 中 F 与 I 独立，连续同号写入可以让 C 超出 ±1。候选 G 有界只限制每一步写入项的大小。

<!-- side -->

### 每个中间量有什么形状

在单个时间步，输入 (B,d)，每个门及 C、H 都是 (B,h)。与 GRU 一样，读出层把 H 映射到任务的输出维度。训练字符语言模型时输出维度是字符表大小 V。

手写行张量加法与框架参数对应为 `x @ W_ih.T + b_ih + h @ W_hh.T + b_hh`。

<!-- pagebreak -->

## 03 记忆梯度和输出范围

冻结门与候选时，C_t 对 C_prev 的直接导数是 F。固定一个坐标的 F=f，跨 20 步的直接导数就是 f 的 20 次方。在完整图里，C 还会通过 H 改变后续门与候选，必须把这些路径也加进去。保留直接路径仍需结合反传窗口才能给早期输入分配梯度。

程序设 C_0=0，固定每步写入 0.8×0.9，O=0.5。f=0.99 时，第 20 步 C≈13.11，H≈0.50，直接梯度约 0.81791。f=0.5 时梯度约 9.54e−7。f=1 的理想极限下，固定追加 0.72 会让 C 随步数线性增长。

输出处的 tanh 压缩 C，O 再缩放，因此普通 LSTM 的 H 受 ±1 限制。大幅度 C 也会让读出用的 tanh 接近饱和，所以保留 C 的梯度与经 H 读取的梯度要分别分析。

<!-- side -->

![固定门值下第 20 步的 C 和 H](../../reports/ch09/figures/9_2_cell.png)

教材第 4 题涉及 C 与 G 的区别。请沿公式指出哪一个量会重复累积，再解释输出处 tanh 的位置。图中 f=1 是手工极限值。

<!-- pagebreak -->

## 04 手写循环和内置 LSTM

`LSTMLoop` 先按所有时间步算输入仿射项，每一帧再加上由旧 H 得到的循环仿射项。用 `chunk(4, dim=-1)` 拆门，先更新 C、再算 H。收集每步 H 用于读出，末态返回 (H,C)。顺序训练中两者都传给下一批、都 detach，换轮时同时清零。

在双精度核对中，手写与 `nn.LSTM` 共用相同初值，比较完整 logits、末 H/C、初始 H/C 梯度以及各个参数梯度。本次小例记录的这些差值均为 0。正式 float32 训练仍可能因为计算顺序产生小差异。

240 步对照，内置与手写验证 PPL 为 7.324183 和 7.324189，指定内置模型测试 PPL 为 7.907243。参数量均为 25,884。数据、切分、字符表、隐宽与批预算沿用 9.1。

<!-- side -->

![手写与内置 LSTM 的验证困惑度](../../reports/ch09/figures/9_2_training.png)

120 步时把学习率从 0.008 调到 0.004，验证 PPL 由 8.352892 变为 9.636611。两次样例输出都出现多次 `the`。比较时保留相同的 134,400 个训练标签、相同验证集和生成前缀。

<!-- pagebreak -->

## 05 给定宽度怎样比较代价

每个位置，普通 RNN 做一组输入与循环映射，GRU 三组，LSTM 四组。以 d=28、h=64 计算，循环核主要矩阵乘加为 k×h×(d+h)，另有共同的 h×V 读出。这个计数省略偏置、激活和逐元素乘法。实现会使用不同的融合算子，实际计时也受硬件影响。

| 循环核 | 每位置循环乘加 | 模型参数 |
| --- | --- | --- |
| RNN | 5,888 | 7,836 |
| GRU | 17,664 | 19,868 |
| LSTM | 23,552 | 25,884 |

训练包含前向、保留中间量、反向、裁剪和更新。推断用 `inference_mode()`，只保留需要继续传递的状态和输出。逐字生成每次反馈一个字符，吞吐与整批前向不同。

<!-- side -->

### 本机如何测

`inference_probe` 测 CPU 单线程固定形状 (B=32,T=35)，每类预热 10 次、5 组各 40 次，报告组均值的中位数。计时含 one-hot、循环和读出。训练三类均在同一脚本用 240 更新，记录循环秒数。

本次 RNN、GRU、LSTM 的训练为 5.84、1.62、9.24 秒，批推断中位数为 0.53、1.20、0.91 毫秒。训练时间随本机负载波动，此组用于练习测量口径。

比较时先固定数据、张量形状、线程数，再记录多次。读详细 JSON 的 `inference` 和各模型的 `training_seconds`。

<!-- pagebreak -->

## 06 将字符改成词

把 tokenizer 从逐字符拆分换成词。训练先构造词表，用整数标记每个词，再加开头与结尾标记。词表大时 one-hot 代价较高，可用嵌入层代替。变长句子需要掩码排除填充目标，文档边界要显式处理。

本节 `word_probe` 用四个各含三个词的小句子。每行加 BOS、EOS 后长 5，输入取前四项、标签取后四项。词表总长 9，输出头由 28 个字符改为 9 个词，一次监督有 16 个标签。相同句子出现在训练集，示例用来观察机制。

从 BOS 和 `time` 开始，实际生成 `moves forward <eos>`。带 EOS 的模型可以自行发出结束信号，生成循环检测到 EOS 就退出。验证新句时需按句切分数据并用训练词表处理生词。

<!-- side -->

### 和 8.2 联起来

8.2 已实现清洗、分词、词表和反查。词级预测仍然输出下一个 token 的 logits，token 从字符换成词。字符 PPL 的事件单位是字符，词 PPL 的事件单位是词，各自与同单位模型比较。

<!-- pagebreak -->

## 07 预测实数序列

复用 8.1 的带噪正弦序列。连续四个真实观测形成 (B,4,1)，LSTM 每步给 8 维状态。取最后一步 H，再用线性层读出一个实数。目标是第 5 个观测，损失用均方误差，评价用 RMSE。目标时刻按时间分为第 5–604 步训练、605–802 步验证、803–1000 步测试。

程序按固定预算训练 190 次更新，读取 198 个测试目标时，滚动单步 RMSE≈0.2473。闭环预测只在起点给真实历史，此后将预测追加回窗口。135 个共同起点的第 1、4、16、64 步 RMSE 约为 0.2666、0.3579、0.6952、1.1087。单步全集和闭环起点覆盖范围不同。

<!-- side -->

![闭环预测随步长变化的误差](../../reports/ch09/figures/9_2_forecast.png)

程序每次从长度 4 的窗口重新推断，闭环通过数值窗口传递历史。需要让模型持续跨窗口传状态时，应另行配对训练、初始化和评估协议。这里继续使用 8.1 的窗口定义来对照。

<!-- pagebreak -->

## 08 跟做一：算一次记忆更新

在项目根目录新建 `tmp/lstm_follow.py`，按页依次追加下面五段 Python。先算出一格 C 和 H，再核对张量结果。

```python
import torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(92)
c0 = torch.tensor(2.0)
forget = torch.tensor(0.9)
write = torch.tensor(0.8)
candidate = torch.tensor(0.5)
read = torch.tensor(0.25)
cell = forget * c0 + write * candidate
hidden = read * cell.tanh()
print(float(cell), float(hidden))
```

<!-- side -->

### 运行与改动

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/lstm_follow.py
```

预期约 2.2 和 0.244。只把 read 置零：此时 H 为 0 且 C 仍为 2.2。再将 forget 置零，验证旧记忆被切断。继续前恢复原值。

<!-- pagebreak -->

## 09 跟做二：对齐 PyTorch 门顺序

用单步非零 H/C 核对四组权重的顺序，顺便检查输入和状态该在哪一轴加维。

```python
lstm = nn.LSTM(2, 3)
x = torch.tensor([[0.2, -0.1]])
h0 = torch.full((1, 3), 0.1)
c0 = torch.full((1, 3), 0.3)
left = x @ lstm.weight_ih_l0.T + lstm.bias_ih_l0
right = h0 @ lstm.weight_hh_l0.T + lstm.bias_hh_l0
i, f, g, o = (left + right).chunk(4, dim=-1)
c = f.sigmoid() * c0 + i.sigmoid() * g.tanh()
h = o.sigmoid() * c.tanh()
y, (h1, c1) = lstm(x[None], (h0[None], c0[None]))
print(torch.allclose(c, c1[0]), torch.allclose(h, h1[0]))
```

<!-- side -->

### 预期与故障定位

预期 `True True`。交换 i 和 f 的组顺序通常至少一项失败。把 C 初态置零时，f 组对该步的旧记忆项没有贡献，需恢复非零 C 才能完整核对。

<!-- pagebreak -->

## 10 跟做三：两条状态一起传

用 5 步输入分成 3 和 2 步。比较整段与两段的前向结果，再把两个末状态从已有计算图上分离。固定同一模型，并保持默认无 dropout。

```python
series = torch.randn(5, 1, 2)
whole, _ = lstm(series)
part1, (prev_h, prev_c) = lstm(series[:3])
boundary = (prev_h.detach(), prev_c.detach())
part2, _ = lstm(series[3:], boundary)
print(torch.allclose(whole, torch.cat([part1, part2])))
print(prev_h.requires_grad, prev_c.requires_grad)
print([state.requires_grad for state in boundary])
```

<!-- side -->

### 预期与参数对照

预期先是三个 True，边界列表为 [False, False]。将后半段的初态直接删掉，拼接结果通常变化。detach 保留状态值，可以在输出数值相同的同时切掉早期反传路径。

<!-- pagebreak -->

## 11 跟做四：给单词配标签

从一个简单词表起步，表示一个含起止符的训练句。先核对边界目标，再换成另一个句子。

```python
words = ["<bos>", "time", "moves", "<eos>"]
word_id = {word: i for i, word in enumerate(words)}
sentence = ["<bos>", "time", "moves", "<eos>"]
ids = torch.tensor([word_id[w] for w in sentence])
inputs, targets = ids[:-1], ids[1:]
embedded = nn.Embedding(len(words), 3)(inputs)
states, _ = nn.LSTM(3, 4)(embedded[:, None])
logits = nn.Linear(4, len(words))(states[:, 0])
nn.functional.cross_entropy(logits, targets).backward()
print(logits.shape, targets.tolist())
```

<!-- side -->

### 预期与参数对照

形状 (3,4)，标签 [1,2,3]。把句子改成 BOS、moves、EOS，形状变 (2,4)，标签 [2,3]。词表大小仍为 4，EOS 保留在目标里。字典推导中 `enumerate` 提供编号与词。

<!-- pagebreak -->

## 12 跟做五：读出下一个数

回到长度 4 的窗口，各步特征宽度为 1。小批包含两个窗口，取最后一个状态，每条输出一个标量。

```python
obs = torch.tensor([[1., 2., 3., 4.],
                    [2., 3., 4., 5.]])
target = torch.tensor([[5.], [6.]])
core = nn.LSTM(1, 8, batch_first=True)
features, _ = core(obs.unsqueeze(-1))
forecast = nn.Linear(8, 1)(features[:, -1])
loss = nn.functional.mse_loss(forecast, target)
loss.backward()
print(features.shape, forecast.shape)
```

<!-- side -->

### 预期与排错

预期 (2,4,8) 与 (2,1)。删掉 `unsqueeze(-1)` 会丢失每步的单特征轴。标签要保留 (2,1)，以免 (2,) 与 (2,1) 自动广播为错误的两两比较。

<!-- pagebreak -->

## 13 正式复现与综合练习

在 VS Code 选本节任务，或在项目根目录运行。默认复用现有语料，缺少时加 `--download`。去掉 `--guided` 查看词、实数预测和前向计时。加 `--record` 才保存记录，改参数做对照时省略它。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch09/02_lstm.py --guided
& $py exercises/ch09/02_lstm.py
```

打开演示脚本，在 `experiment` 只改 `lower_lr` 的末列，例如从 0.004 改成 0.012。记录 120 步验证 PPL、前缀后 40 字符和训练秒数。用同一配置复跑，再恢复源文件的原值。

<!-- side -->

### 做完带回三项

- 八处 TODO 的门值、H、C 和直接梯度。
- 教材五题的笔记。记录同宽下训练与推断耗时，并解释理论乘加与观测耗时。
- 比较词级 EOS 结束和数值闭环滚动。说明两者的目标是什么，以及多步误差会怎样传播。

下一节 9.3 从教材 PDF 第 367 页、正文第 349 页开始。
