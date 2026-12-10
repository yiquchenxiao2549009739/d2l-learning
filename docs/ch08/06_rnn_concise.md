# 8.6 循环神经网络的简洁实现

覆盖教材 PDF 343–347、正文 325–329 的 8.6.1 至 8.6.2，包括过拟合、多层堆叠和自回归预测三道练习。第347页在 8.7 标题处接续下一节。

## 01 把循环交给框架之后还要做什么

8.5 逐步计算 H_t=tanh(X_t W_xh+H_prev W_hh+b_h)，再用 H_t 产生词表得分。8.6 用 nn.RNN 执行相同的循环。输入仍由8.3的字符加载器给出，模型仍要处理独热、标签对齐、输出映射、损失和生成。

PyTorch 的 Module 注册各个子层，使参数能被优化器发现，也能一起切换设备和保存。实际写程序时，循环层从一批浮点序列建立各步状态，线性层将每格状态变成对下一字符的预测。

本节先在同初值上对照手写与框架，再训练完整字符模型。教材三道题有对应实验，分别观察记小样本、增加层数和处理实数时间序列。

<!-- side -->

### 阅读与复现

第1–12页讲原理与实测。第13–17页把五段跟做代码追加到同一个文件。第18页运行正式实验和计时，第19页完成综合练习。

### 要完成的管线

字符 ID → 时间优先独热 → 循环层 → 线性读出 → 交叉熵。生成时用同一前向先预热，再逐字符回填预测。

<!-- pagebreak -->

## 02 逐步追踪输入与输出的形状

设 B 是批大小、T 是时间步数、V 是词表大小、H 是隐状态宽度。加载器给字符 ID (B,T)。转置后独热得到 (T,B,V)。默认 nn.RNN 的时间轴在前，使第 t 个切片恰好是同一时刻所有行的输入。

循环层返回 output 和 h_n。单层单向时，output 是 (T,B,H)，表示每个时间步的隐状态。h_n 是 (1,B,H)，装的是整段最后一步的状态。用 Linear(H,V) 形成 (T×B,V) 的字符得分。标签要按 Y.T.reshape(-1) 排列。

![从字符 ID 到词表得分，末状态有独立的层轴。](../../reports/ch08/figures/8_6_shapes.png)

<!-- side -->

### 教材例子的数值

教材 B=32、T=35、V=28、H=256。输入独热为 (35,32,28)。循环层输出 (35,32,256)，末状态 (1,32,256)，线性读出后得到 (1120,28)。

### output 所代表的量

PyTorch 循环层返回的 output 还在隐状态空间。字符类别数由线性层的输出宽度决定。交叉熵直接接收映射后的 logits。

<!-- pagebreak -->

## 03 区分时间、层数与方向

num_layers=L 时，每一步中下一层读取上一层的输出。顶层的 H_t 出现在 output。h_n 还保留了每一层最后一步的状态，单向形状是 (L,B,H)。把它继续传到下一批时，每层都有自己的历史。

若设 batch_first=True，输入改为 (B,T,V)，output 变成 (B,T,H)。h_n 的三个轴始终按层、批量、隐宽排列。对应训练的 Y 要按同一种优先顺序展平。

教材包装类还考虑 GRU、LSTM 和双向。GRU 的末状态仍是一个张量。普通无投影 LSTM 返回 (h_n,c_n)，两个状态的形状相同。双向时方向数 D=2。隐状态第一轴是 L×D。输出宽度随方向增为 D×H。

<!-- side -->

### 先保持因果方向

本节预测下一字符，只使用当前和之前的真字符。双向层在每格还能看窗口右侧，直接拿来计算这项自回归损失会读到未来。

### 一个实测形状

T=9、B=3、H=16、L=2时，时间优先 output=(9,3,16)，batch_first 输出 (3,9,16)。两者的 h_n 都是 (2,3,16)。复制相同参数后交换对应轴即可得到同样结果。

<!-- pagebreak -->

## 04 让手写和框架使用相同矩阵

手写将输入按 X_t W_xh 右乘，W_xh 的形状是 (V,H)。框架保存 (H,V) 形状的 weight_ih_l0。前向使用它的转置。循环矩阵 weight_hh_l0 和线性权重也要从手写矩阵转置复制。

nn.RNN 默认有 bias_ih_l0 与 bias_hh_l0。前向把两者加到同一个预激活中。手写只有一个 b_h，所以把它复制给 bias_ih，将 bias_hh 置零。若两组偏置都参与普通 SGD，它们收到相同梯度，有效偏置的更新会叠加两次。

本节做等价对照时冻结第二组偏置，后续每层沿用单组可训练偏置。这样普通 SGD 可对齐。单独演示框架默认初始化和默认双偏置的实验会明确标出。

<!-- side -->

### 参数数目怎样数

单层手写有 VH+H²+H+HV+V 个训练参数。框架保存了额外的 H 个偏置。V=28、H=128时，保存23,836个，正式实验可训练23,708个。

### 变更偏置策略时

去掉冻结会增加 H 个可训练量。即使初始前向相同，只要学习率相同，有效偏置也不会继续按原来的路径更新。

<!-- pagebreak -->

## 05 在相同批次上检查五次更新

用《时光机器》的连续小批，同一状态读取顺序，B=4、T=7、H=16、float64。把8.5的手写参数复制进框架层，比较得分、末状态、平均交叉熵及各组梯度。

每次反向后按同一个数学规则做全局裁剪，阈值0.08，学习率0.4。一共五次均触发裁剪。前向得分、末状态和损失的最大差为0。梯度最大绝对差约1.08e-19，更新后的映射参数差约4.34e-19。

实际训练使用框架的 clip_grad_norm_。框架裁剪计算包含小稳定项。这里的五步核对单独共用同一比例，便于在每次更新后逐项比较。

<!-- side -->

### 为什么多比几项

损失接近不能保证每个字符位置对齐。完整核对逐行比较得分，比较末状态时去掉框架的层轴，再把映射权重梯度转置回手写的方向。

### 浮点精度

短实验使用 float64。百轮正式训练沿用8.5的 float32。运算合并、归约路径和逐步累加可形成微小数值差异，长训练按各自结果记录。

<!-- pagebreak -->

## 06 用相同的数据切分训练

沿用8.5的28项词表。前10,000字符训练，之后分别留3,000字符验证和测试。正式配置为顺序分区、B=32、T=35、H=128、100轮、SGD 学习率1与梯度裁剪阈值1。

每轮初始化状态。顺序分区的后续批使用上批末状态的 detach，保留历史数值。若改用随机采样，则每批重置。原始 logits 和整数标签求平均交叉熵，更新顺序是清梯度、前向、反向、裁剪、优化器 step。

训练时累积在线损失。冻结评价按每段的真字符连续前向，用2,999个下一字符标签评分。验证和测试在本段各自从零状态起步。选定末轮后，再测测试段并从固定前缀生成新字符。

<!-- side -->

### 沿用的可比条件

数据、初始化映射及加载器种子沿用8.5顺序版，正式训练用 CPU 单线程、float32。两次运行共享初值与批次规则。

### 下一批如何传状态

同一行才对应同一字符流。detach 切断过去窗口的图。换轮重新划分时，之前的排列和状态不能当作本轮的起点。

<!-- pagebreak -->

## 07 训练前后怎样读结果

![同一冻结模型在训练段和验证段上的字符困惑度。](../../reports/ch08/figures/8_6_training.png)

第100轮共800次更新，正式训练未触发裁剪。在线训练 PPL 6.767356，冻结训练 6.713780，验证 8.293084，固定末轮测试 8.627747。按同一字符切分，8.5手写顺序版测试为8.595807。

从相同前缀 time traveller 开始，初始模型反复生成 tbbqxavs 一类的片段。训练后出现 dimensions and the time track，句段仍有重复。训练提高了本次统计的字符预测能力。长段生成如需衡量连贯性，仍要阅读真实输出。

<!-- side -->

### 为什么保存两条训练指标

在线 PPL 使用一轮过程中不同的权重。冻结训练 PPL 使用轮末同一权重，才和冻结验证曲线处在同一评分时点。

### 和教材输出的关系

教材展示256隐单元、500轮与其设备上的训练困惑度。本节默认用较短预算，报告独立留出困惑度。第18页给出切换宽度和轮数的命令。

<!-- pagebreak -->

## 08 计时要把工作量对齐

在同一设备上固定真实批次 B=32、T=35、H=128 和初值。计时包括字符独热、完整前向、交叉熵与反向。输入预先驻留设备。每类先预热4次，计5组，每组测8次再取每批中位数。CUDA 计时段前后都同步。

![每批前向、交叉熵和反向的本机中位耗时。](../../reports/ch08/figures/8_6_timing.png)

CPU 单线程手写2.865 ms，框架3.144 ms，本次短测接近。RTX 4060 Laptop 上手写6.500 ms，框架0.832 ms，约快7.8倍。框架后端可融合循环计算并减少逐步 Python 调度和 CUDA 启动开销。

<!-- side -->

### 这项计时的范围

具体到一个预热后的批次。数据加载、主机传输、优化器更新和保存不在计时内。更换设备、序列长度、批量或后端时，需要测量新的工作量。

### 同设备得分差

计时批的前向最大差在 CPU 约1.28e-9，CUDA 约7.93e-7。两个设备都比较各自设备上的手写与框架，浮点运算路径不同。

<!-- pagebreak -->

## 09 第1题怎样看见过拟合

专门取训练段开头128个字符，只训练127个目标。验证取独立留出段的前1,000字符。用 H=128 的框架默认初始化，Adam 学习率0.005，每轮整条短序列更新一次，共150次。

![同一模型对短训练串与独立验证串的困惑度，纵轴为对数尺度。](../../reports/ch08/figures/8_6_overfit.png)

第1轮冻结训练 PPL 25.2848，验证25.9070。第20轮验证约16.9542。第150轮的训练 PPL 降到1.0036，验证则升到829.4392。这是典型的训练集记忆与留出失配。只看训练 PPL 会误判后期模型。

<!-- side -->

### 怎么做可核对的对照

把训练串和验证串固定下来。各用同一组冻结权重评分。验证域始终不参与更新，本实验用曲线观察现象。

### 为什么练习用短语料

大量参数只面对127个反复出现的目标，容易把上下文记牢。预测其他段时，模型往往过于偏向训练片段的字符。

<!-- pagebreak -->

## 10 第2题多一层会发生什么

把 num_layers 从1改为2时，两个隐层在每个时刻依次计算。第一层读独热，第二层读第一层的状态。输出线性层仍只看顶层，输出类别数不变。零初状态必须从 (1,B,H) 改为 (2,B,H)。

用相同字符数据、H=64、SGD 学习率1、30轮顺序分区，比较一层与两层。第一层和读出采用同一初值，新增层用固定种子的权重。可训练参数为7,772和16,028。末轮验证 PPL 为9.995284和16.994353。两层方案能前向和更新，当前初始化与预算下验证结果较高。

增加一层引入另一组输入映射和循环连乘。更深模型的梯度与优化条件会改变。要研究深度本身，可进一步按参数量与训练成本匹配，并用验证集独立比较设置。

<!-- side -->

### 标签形状保持相同

堆叠不会改变时间步 T 和批大小 B。一层、两层都对每格预测同一个目标。变的是隐状态第一轴和内部参数。

### 对照只读验证

深度对照两组各更新240次。本节的正式测试只属于先确定的128隐单元单层配置。

<!-- pagebreak -->

## 11 第3题用 RNN 预测 8.1 的实数

8.1 的带噪正弦序列每格是实数。用最近4点预测下一点，输入改为 (B,4,1)，不做独热。RNN 读取4格，线性层将顶层末状态映射为1个数。损失改为平方误差，评价用 RMSE。

复用8.1的1,000点数据、600个训练标签及同一时间切分。两模型各训练5轮、190次更新。滚动单步使用新观察值。固定起点闭环从真实4点窗口开始。每个窗口重建状态，步步用预测值滚动回填。

![共同135个测试起点上的闭环多步 RMSE。](../../reports/ch08/figures/8_6_forecast.png)

<!-- side -->

### 本机结果

测试滚动单步 RMSE 为 RNN 0.258028、MLP 0.217437。共同测试起点上闭环64步为1.071100与0.746654。两个结构的参数量为97和61，使用各自初始化。

### 两种 RMSE 的样本

滚动单步覆盖测试段198个标签。每个闭环跨度在同一批135个起点上测，闭环图的第1点只覆盖这135个起点。

<!-- pagebreak -->

## 12 独立复现时先检查这四个接口

第一，查循环层的输入宽度是否等于独热的类数。第二，核对末状态的第0轴是层数乘方向数。第三，确定输出得分的行顺序，并用同样顺序展平标签。最后，记录状态何时重置或分离计算图。

保存参数时用 state_dict，恢复前要重建相同层数、隐宽和读出宽度。词表顺序也要一致。推理每次提供一段前缀，初始化一份新状态。训练设备和输入设备要一致，零状态可以从权重创建，继承其 dtype 与 device。

接下来用两条玩具字符流跑五个步骤。确认标签顺序和输出形状后，再上真实语料。玩具模型每次训练可从零状态开始，因为它每轮都重新读取同两条完整的短流。

<!-- side -->

### 排错顺序

shape 异常先打印 X、独热、hidden、h_n 和 logits。交叉熵不下降时先检查标签错位，再查状态初始化和优化器是否包含读出层。

### 下一节的衔接

本节用框架运行整个反传。8.7 将拆开链式求导，解释远处时间步的梯度为什么会衰减、放大或被截断。

<!-- pagebreak -->

## 13 跟做一 构造可手算的两个字符窗

在项目根目录打开 PowerShell。用 VS Code 新建 .cache/8_6_follow.py，将这段写入文件。后四段依次追加，每次保存后重新运行。

```python
import math
import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(8606)
torch.set_num_threads(1)
letters = 'abcd'
v, h, layers = len(letters), 8, 1
ids = torch.tensor([[0,1,2,3,0,1,2], [1,2,3,0,1,2,3]])
x, y = ids[:, :-1], ids[:, 1:]
encoded = F.one_hot(x.T, v).float()
labels = y.T.reshape(-1)
print('input / labels:', tuple(encoded.shape), labels[:6].tolist())
```

<!-- side -->

### 创建目录与运行

```powershell
$env:PYTHONUTF8 = '1'
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
New-Item -ItemType Directory -Force .cache | Out-Null
# 保存后运行
& $py .cache/8_6_follow.py
```

### 核对输出

课程示例的独热为 (6,2,4)，前6个标签 [1,2,2,3,3,0]。前两项分别是时间0的两行。改用 y.reshape(-1)，前6项会变成第一行的标签。核对后恢复。

<!-- pagebreak -->

## 14 跟做二 封装循环与线性读出

追加代码。在同一 Module 注册 rnn 与 readout。演示模型默认使用框架的两组循环偏置。用带层轴的零状态开始前向。

```python
class CharLM(nn.Module):
    def __init__(self, v, h, layers):
        super().__init__()
        self.v = v
        self.rnn = nn.RNN(v, h, num_layers=layers)
        self.readout = nn.Linear(h, v)

    def forward(self, ids, state=None):
        samples = F.one_hot(ids.T, self.v).float()
        hidden, state = self.rnn(samples, state)
        return self.readout(hidden.reshape(-1, hidden.shape[-1])), state


net = CharLM(v, h, layers)
h0 = net.readout.weight.new_zeros(layers, x.shape[0], h)
```

<!-- side -->

### 在代码里找到三个轴

RNN 返回 (T,B,H) 的状态序列。reshape 保留最后一个隐轴，前两轴展成12行。readout 将每行从8维映射到4类。

### 训练之前试层数

将 layers 设为2，隐状态的第一维从1变成2，输入和 logits 不变。第15页的检查可以验证。先以默认1层跑一遍。

<!-- pagebreak -->

## 15 跟做三 验证一次批前向与损失

追加代码。用两个不同的手段查看得分。第一种直接调用模型。第二种调用一次循环层并检查线性投影。如果顺序正确，两种得分逐行一致。

```python
scores, final = net(x, h0)
sequence, last = net.rnn(encoded, h0)
other = net.readout(sequence.reshape(-1, h))
torch.testing.assert_close(scores, other)
torch.testing.assert_close(final, last)
loss = F.cross_entropy(scores, labels)
uniform = F.cross_entropy(torch.zeros_like(scores), labels)
print('sequence / state / scores:', tuple(sequence.shape),
      tuple(final.shape), tuple(scores.shape))
print('uniform PPL:', f'{math.exp(uniform):.6f}')
```

<!-- side -->

### 可见读数

默认打印 (6,2,8)、(1,2,8) 与 (12,4)。换成两层后仅末状态第一轴变2。零 logits 的 PPL 为4。初始模型的交叉熵会随初始化与层数改变。

### 一个位置怎样找

得分第0行表示时间0和批量行0。第1行表示同一时间的批量行1。第2行才进入下一时间。

<!-- pagebreak -->

## 16 跟做四 训练周期串并做冻结评分

追加代码。两条短流是固定练习样本，训练80次。每次从零状态开始。训练结束后用同样的窗口和标签核对下一字符是否正确。

```python
optimizer = torch.optim.Adam(net.parameters(), lr=.03)
updates = 80
for _ in range(updates):
    optimizer.zero_grad(set_to_none=True)
    logits, _ = net(x, h0)
    F.cross_entropy(logits, labels).backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.)
    optimizer.step()

net.eval()
with torch.no_grad():
    logits, _ = net(x, h0)
    hits = int(logits.argmax(1).eq(labels).sum())
    print('trained:', hits, '/', len(labels),
          f'PPL {math.exp(F.cross_entropy(logits, labels)):.6f}')
```

<!-- side -->

### 核对末次

80次后应达到12/12，PPL 约1.001510。改成5次时预期10/12、PPL 约2.300941。比较后恢复80。两组指标都是训练样本上的读数。

### 为什么要改 mode

循环层在这里没有 dropout，eval 便于明确评分阶段。no_grad 负责关闭自动求导。模式与梯度开关有不同作用。

<!-- pagebreak -->

## 17 跟做五 预热后续写并核对恢复

追加代码。从 ab 读入完整前缀，再生成4个字符。随后用新的同形模型加载参数，比较得分，确认 num_layers 与读出层都被保存。

```python
prefix = 'ab'
pred = [letters.index(c) for c in prefix]
with torch.no_grad():
    z, state = net(torch.tensor([pred]))
    for _ in range(4):
        pred.append(int(z[-1].argmax()))
        z, state = net(torch.tensor([[pred[-1]]]), state)
    restored = CharLM(v, h, layers)
    restored.load_state_dict(net.state_dict())
    recovered, _ = restored(x, h0)
    torch.testing.assert_close(recovered, logits)
print('generated:', ''.join(letters[i] for i in pred))
print('restored logits: match')
```

<!-- side -->

### 预期结果

默认一层、80次训练后，生成 abcdab。将 prefix 改为 bc，应生成 bcdabc。同一份参数恢复前后的得分应一致。

### 记住这条路径

第一枚新字符由前缀末位置的得分给出。之后每次只输入最新生成的一个字符，并传递前一步的末状态。

<!-- pagebreak -->

## 18 在项目根目录复现正式实验

缺少《时光机器》语料时，在第一条演示命令后加 --download。默认顺序分区，程序还会运行教材三题实验和五步等价对照。

```powershell
$env:PYTHONUTF8 = '1'
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$demo = 'lessons/ch08/06_rnn_concise.py'
& $py $demo --guided --record
& $py $demo --benchmark --record
& $py tools/build_rnn_concise_figures.py
& $py tools/verify_rnn_concise.py
```

默认会打印800次更新、验证约8.293084、测试约8.627747。指标位于 reports/ch08/8_6_metrics.json。计时独立写入 8_6_benchmark.json。

<!-- side -->

### 预算和采样变化

```powershell
& $py $demo --guided --epochs 5 --hidden 32 --random
& $py $demo --guided --epochs 500 --hidden 256
```

短预算命令用于试改变采样，报告文件保持原样。256和500对应教材宽度与轮数，使用项目的冻结评分流程。计时可在有 CUDA 的机器上自动比较两个设备。

### 可用的操作入口

VS Code 的8.6完整演示启动默认中文输出，另有综合练习入口。需要结构化结果时，省去 --guided。

<!-- pagebreak -->

## 19 综合练习与三道教材题

打开 exercises/ch08/06_rnn_concise.py，从 TODO 1 开始。在双层网络中完成输入形状、两个输出、交叉熵、参数更新和贪心生成。每填好一组，在项目根目录运行。

```powershell
& $py exercises/ch08/06_rnn_concise.py
```

两条短流应达到12/12，PPL 约1.001492。给 abc 时下一项为 d。集中反馈时请解释为什么两层初状态的首轴是2，为什么循环层输出还要读出，以及为什么标签必须与时间优先的得分同步。

<!-- side -->

### 对照教材三题

第9页用独立验证观察记忆小训练串。第10页量化增加层数如何改变状态与参数。第11页把字符模型的独热和分类读出换成实数输入与回归读出。

### 下一节

第8章还剩 8.7「通过时间反向传播」，始于教材 PDF 第347页、正文第329页。
