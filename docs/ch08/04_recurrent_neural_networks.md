# 8.4 循环神经网络

覆盖教材 PDF 330–335、正文 312–317 的 8.4.1 至 8.4.4 和四道习题。PDF 第335页在 8.5 标题前结束本节。

## 01 用一个会更新的状态承接历史

8.3 的三元模型只看最近两个词元。更早的词元仍可能有用，逐步扩大计数表却需要存储更多组合。循环神经网络每读入一项，就把当前输入和已有状态结合，更新对历史的摘要。

把第 t 步的输入写作 X_t，上一状态写作 H_prev。执行 H_t=f(X_t,H_prev) 后，用 H_t 产生本步输出，再把 H_t 传给下一步。若起点状态固定，递推展开后 H_t 依赖从开头到当前的输入。状态的宽度固定，它能保留多少信息取决于参数、输入和训练。

![展开三个时间步。绿色箭头递交状态，输出在各自时间步产生。](../../reports/ch08/figures/8_4_unroll.png)

<!-- side -->

### 本节的阅读路线

第1–11页讲原理及实测，第12–16页把五段代码写入同一文件。第17页跑完整实验，第18页做综合练习和回看教材题。

### 隐层与隐状态

4.1 的隐层是输入和输出之间的变换。按样本独立运行的 MLP 每次只看传入的特征。RNN 的隐状态还要成为下一步的输入。同一套循环权重在不同时间步反复使用。

<!-- pagebreak -->

## 02 写出一层 RNN 的完整形状

设 B 为批量大小，d 为每步输入宽度，h 为隐状态宽度，q 为输出类别数。X_t 是 (B,d)，旧状态是 (B,h)。把两条线性映射相加并施加激活，得到 H_t=tanh(X_t W_xh+H_prev W_hh+b_h)。分类得分 O_t=H_t W_hq+b_q。

W_xh、W_hh、W_hq 的形状依次为 (d,h)、(h,h)、(h,q)。两条映射先落在同一个 (B,h) 空间，b_h 的 h 个值沿批量维广播。输出的 q 个偏置以相同方式广播。

模型参数总数是 d×h+h×h+h+h×q+q。字符独热 d=q=28、h=8 时共548个。时间步变长会增加计算量，训练时还可能保存更多中间激活。权重的份数不随时间步增加。

<!-- side -->

### 行和时间各做什么

同一时间步内，各行独立更新各自状态，但共享参数。不同时间步顺序依赖上一状态。文中的完整输入按 (B,T,d) 排列，每次沿轴1取出 (B,d)。

### 代码中的转置

公式按右乘记 W_xh 为 (d,h)。在 PyTorch 中，Linear 将权重存成 (h,d) 并在前向时取转置。本节演示类把输入偏置放在 input_map，memory_map 使用 bias=False，正好保留一个 b_h。

<!-- pagebreak -->

## 03 两次矩阵乘法为什么能合并

把 X_t 与 H_prev 沿列拼接，把 W_xh 与 W_hh 沿行拼接。相乘时，对每个输出单位先把第一段 d 个乘积求和，再把第二段 h 个乘积加上。这正是 X_t W_xh+H_prev W_hh。

教材例子的 X 和旧 H 形状是 (3,1) 和 (3,4)，相应权重形状是 (1,4) 和 (4,4)。分两次乘的结果是 (3,4)，合并时则用 (3,5) 乘 (5,4)，仍得到 (3,4)。本节用固定数值核对，两者最大差为0。

对单个字符做独热时，向量中只有词元 ID 对应的一格为1。独热行乘 W_xh 只会取出 W_xh 的那一行。因此独热映射可以写成查表。8.5 会正式展开字符独热编码及从零实现。

<!-- side -->

### 为什么偏置只加一次

拼接等式只把两个矩阵乘法合并。加 b_h 和用 tanh 都在合并之后。分别对 X 与 H 做 tanh 再相加，结果一般不同。

### 一个可手算的数

固定矩阵例子首行 X=1，W_xh 第一列是1，旧 H 首项为0。循环权重第一列只有第一项0.5，总结果第一项等于1。

<!-- pagebreak -->

## 04 同一个当前输入也能给出不同输出

用一个标量隐状态看清递推。令 h_0=0，h_t=tanh(x_t+0.8 h_prev)，再令两类得分为 [−h_t,h_t]。两条序列首步分别输入 +1 和 −1，后四步都输入0。

首步状态约为 ±0.761594。下一步虽然两条输入同为0，但旧状态符号不同，新状态仍为 ±0.543617。到第5步约为 ±0.247769，两条预测类1的概率分别为0.621410、0.378590。历史的影响仍可观测，并随着递推减弱。

![相同的后续输入经过不同旧状态，给出不同的轨迹和概率。](../../reports/ch08/figures/8_4_history.png)

<!-- side -->

### 第2题 过去如何进入条件概率

第1步把 x_1 写入状态。只要 H_prev 已经依赖此前输入，第 t 步 H_t 就可以带着这些影响再加入 x_t。读出 O_t 的 softmax 可表达 P(x_(t+1)|x_1,…,x_t) 的模型估计。

### 表达能力与实际记忆

两段历史若被映射成同一个状态，后续又收到一样的输入，模型就会产生相同结果。状态是可学习的压缩表示。

<!-- pagebreak -->

## 05 对齐输入、输出和下一个字符

在字符级语言模型中，以 machine 为一段序列，输入是 machin，标签是 achine。第3步读 c，接续前两步的状态，得到对 h 的预测。8.3 的取批已经完成这种整体右移，每个格子的标签对应原文下一位置。

![每一列上方是当前字符，下方是同一步的下一字符标签。](../../reports/ch08/figures/8_4_alignment.png)

对于词表大小 V，输出层为每个输入位置产生 V 个 logits。批量优先的形状是 (B,T,V)，标签是 (B,T)。用 reshape 展成 (B×T,V) 与 (B×T,) 后交给交叉熵，两边保留同一行和时间顺序。

<!-- side -->

### 第1题 需要多少输出

每步每个样本需要 V 个得分。《时光机器》字符词表有28项，所以每个字符位置得到28维；整批同一步为 (B,28)。

### 另一种布局

若得分按 (T,B,V) 存储，标签也要先转成 (T,B) 再展平。形状对齐的检查还应包含行号与时间号。交叉熵接收原始 logits，内部稳定地计算 log-softmax。

<!-- pagebreak -->

## 06 困惑度怎样读

给定真实标签 y_t 和模型概率 p_t，单位置的损失是 −ln p_t。按所有有效标签的数量 N 求平均得到 L，再取 exp(L) 就是困惑度。这与 8.3 的计数模型使用同一个评分定义。

公式也可以读成 PPL=(p_1×…×p_N)^(−1/N)，即正确标签概率的几何平均数的倒数。例子中两次分别给出0.5和0.25，平均负对数约1.039721，困惑度约2.828427。正确标签的概率都为1时，PPL 为1。只要有一个有效标签的概率为0，理论困惑度就是无穷。

给28个类都分配1/28时，平均损失 ln28，PPL 为28。

真实标签处的概率越低，困惑度越高，可能超过均匀参照。

<!-- side -->

### 为什么先对数再平均

长序列的概率连乘很快变小。用对数相加既容易计算，也能按标签数归一。这里只在评分协议、词表与有效位置一致时比较模型。

### 两个容易误读的点

困惑度按几何平均推导，也可理解为一组等概率选项的等效数量。把每批困惑度做算术平均会改变结果。应先汇总各批总损失和有效标签数，再统一取指数。

<!-- pagebreak -->

## 07 跨小批量传状态与断开梯度

从顺序分区得到的相邻批中，下一批同一行接着上一批的原字符流。此时可把上一批最后一步的状态用作下一批初值。换一轮、换一条行流或读取随机窗口时，应按数据边界重置状态。

跨批保持状态值与跨批保留计算图是两个操作。detach() 保留张量里的值，并令后续损失沿这一条状态路径到此停止反传。清零会改变前向预测，detach 的当下前向值保持相同。

用整条小序列和切成两个连续半段的版本比较。只要第二段使用第一段的末状态、参数相同，输出应对齐。再让后半段损失反传，比较 detach 前后的早期输入梯度，就能直观看出计算图的边界。

<!-- side -->

### 和 8.3 的两种取批接上

顺序分区依赖固定行顺序，不能把某一行的状态交给另一行。随机采样偶尔接上原位置，在整体训练协议里按独立窗口处理。

### 这里要区分三个量

各步共享权重并更新隐状态。反向传播沿状态之间的依赖计算梯度。后续章节用截断的时间反传控制图的长度。

<!-- pagebreak -->

## 08 第3题 长链条怎样改变梯度

先看标量递推 h_t=tanh(a h_prev+x_t)。导数是 a(1−h_t²)。末状态对初始状态的导数，要把沿途每一步的导数相乘。向量情形对应按顺序连乘雅可比矩阵，梯度大小还取决于当前状态与传播的方向。

取所有输入和初始状态为0，则整个前向保持0。这一轨迹上 tanh 的导数为1，所以经过 k 步得到 a^k。本机用自动求导核对 a=0.5、1、1.5 三种情况，到40步约为9.09e-13、1、1.11e7。

![零状态轨迹中的梯度变化。纵轴是对数尺度。](../../reports/ch08/figures/8_4_gradients.png)

<!-- side -->

### 缩小与放大

反复乘小于1的有效倍率会使远端梯度变小。大于1时可能放大。真实网络的 tanh 若饱和，导数也会缩小，所以单看循环权重的大小不足以概括所有轨迹。

### 后续怎样处理

梯度裁剪限制送入优化器的梯度大小。截断控制反传跨度。它们各自控制不同问题。8.5 将用梯度裁剪训练字符模型，后续门控单元再处理较长的依赖。

<!-- pagebreak -->

## 09 设计一个需要记忆的对照

人工样本每条含6步。第1步是目标标记0或1，后5步是由2、3组成的干扰项。32种后缀各与两个标记配对，所以始终存在后5步完全相同、目标相反的一对样本。

用种子8402按后缀划分，24种后缀训练、8种留出，分别有48和16条。两个方案都用4维独热、8维状态和2个末步得分，共122个参数。同一起点用 Adam 0.03 做120次整批更新。只用最后一格交叉熵监督首标记，任务直接检查记忆。

第一个方案让状态照常递推。第二个方案在每步用零初值，只有最后一步的输入能改变末步概率。此外，将已训练的循环模型保留权重，只在测试时改为每步清零，检验模型是否依赖状态。

<!-- side -->

### 为什么按后缀切分

同一后缀的两种标记留在同一集合。这样测试仍有两两配对，使用的后缀都没有参加训练。同一后缀若只给出同一个类别，每对恰好答对一条。

### 读懂最终标签

在这个人工任务里，标签是最早的标记，只对末步打分。真正字符语言模型用的是右移一位的标签，通常在所有有效时间步都计算损失。

<!-- pagebreak -->

## 10 读出模型是否用了状态

保留状态的模型训练120步后，留出集正确16/16，交叉熵约0.000057。同起点训练的每步重置模型正确8/16，交叉熵0.693147，接近二分类均匀概率。相同末项只能给出相同分布，每对相反标签中至多答对一个。

将已学模型的状态递推切断后，测试同样变为8/16。此时权重完全相同，两条同后缀样本的正类概率差由平均0.999886变成0。这个对照直接检查了网络使用早期信息的能力。

![左侧为训练损失，右侧为三种留出评分。](../../reports/ch08/figures/8_4_delay.png)

<!-- side -->

### 结果适用在哪里

数据刻意控制成短后缀、平衡配对。结果说明这个小模型在本次任务学会利用早期标记。实际文本有更长、更复杂的依赖，训练效果要独立检查。

### 训练曲线如何记录

第0步、每5步和最后一步，在训练整批上重新前向计算交叉熵。留出后缀只在更新结束时评分。

<!-- pagebreak -->

## 11 在原书字符批上核对形状

沿用 8.3 的数据加载器，取《时光机器》前10,000个字符，顺序分区第一批 (32,35)，每个字转为28维独热。首行窗口前10项是 'time machi'，标签是 'ime machin'。整批独热为 (32,35,28)，状态 (32,35,8)，得分 (32,35,28)，标签共1,120个。

固定种子的初始权重在这批上的 PPL 为28.597170。零 logits 给出均匀分布，PPL 为28。这里仅在原书做前向与指标核对。8.5 会持续训练这个类型的字符模型，再进行续写。

<!-- side -->

### 第4题 语言模型还要处理什么

长依赖难记、逐步计算难并行。字符粒度增加时间步数。训练时给的历史是真实字符，生成时后续要读自己预测的字符，错误可能沿生成累积。

### 评价的局限

较低的困惑度反映真实下一项获得较高的概率。生成文本是否通顺，还与解码、提示和长距离依赖有关。要结合相同数据协议和生成观察解释结果。

<!-- pagebreak -->

## 12 跟做一 做出错位的字符批

在项目根目录打开 PowerShell 并创建 .cache。用 VS Code 新建 .cache/8_4_follow.py。第12–16页的代码按顺序追加到同一个文件，每次保存后重新运行。

```python
import math
import torch
from torch.nn import functional as F

text = 'machine'
alphabet = sorted(set(text))
size = len(alphabet)
ids = torch.tensor([[alphabet.index(c) for c in text]])
steps = 6
x = F.one_hot(ids[:, :steps], size).double()
y = ids[:, 1:steps+1]
print('alphabet:', ''.join(alphabet))
print('X/Y:', tuple(x.shape), tuple(y.shape), y.tolist())
```

<!-- side -->

### 建目录和运行

```powershell
$env:PYTHONUTF8 = '1'
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
New-Item -ItemType Directory -Force .cache | Out-Null
# 保存文件后运行
& $py .cache/8_4_follow.py
```

### 预期输出

排序后字符表顺序为 acehimn。X 和 Y 分别对应 machin 与 achine。X 编成 (1,6,7)，Y 为 (1,6)。把 T 暂设为4时，首尾取窗应变为 mach 和 achi，再恢复6。

<!-- pagebreak -->

## 13 跟做二 每步计算状态和得分

追加代码。先准备三个矩阵和两个偏置，再循环六步，记录每个时间步的输出。这里按公式用矩阵右乘。

```python
width = 4
g = torch.Generator().manual_seed(8411)
dims = [(size,width), (width,width), (width,size)]
weights = [(.2 * torch.randn(s, generator=g, dtype=x.dtype))
           .requires_grad_() for s in dims]
wx, wh, wy = weights
bh = x.new_zeros(width, requires_grad=True)
by = x.new_zeros(size, requires_grad=True)


def run(sequence, h=None):
    if h is None:
        h = sequence.new_zeros(sequence.shape[0], width)
    out = []
    for current in sequence.unbind(dim=1):
        h = torch.tanh(current @ wx + h @ wh + bh)
        out.append(h @ wy + by)
    return torch.stack(out, dim=1), h


scores, last = run(x)
print('last / logits:', tuple(last.shape), tuple(scores.shape))
```

<!-- side -->

### 核对一次循环

current 从时间轴上取出一个 (1,7) 切片。h 形状固定 (1,4)。函数每步都使用相同的参数，最终堆叠得到 (1,6,7) 得分。

### 改一个宽度

试把 width 调为8。最终状态第二维会从4变为8，得分仍是7类。恢复4后继续跟做。

<!-- pagebreak -->

## 14 跟做三 对每一格的下一字评分

继续追加。展平标签与得分，用交叉熵实现逐个标签的负对数评分，再核对均匀参照。

```python
targets = y.reshape(-1)
flat = scores.reshape(-1, size)
flat_loss = F.cross_entropy(flat, targets)
manual_loss = -flat.log_softmax(1)[torch.arange(len(targets)),
                                   targets].mean()
uniform = F.cross_entropy(torch.zeros_like(flat), targets)
print('flat:', tuple(flat.shape), tuple(targets.shape))
print('uniform:', f'{uniform:.6f}', f'{math.exp(uniform):.6f}')
assert torch.allclose(flat_loss, manual_loss)
```

<!-- side -->

### 预期输出

得分矩阵 (6,7)，标签 (6,)。零 logits 的交叉熵约1.945910，PPL 为7。初始随机模型的 PPL 会随初始化改变，跟做以固定种子为准。

### 读代码中的两个损失

flat_loss 用 logits 直接算。manual_loss 先得到各候选的对数概率，再用标签索引选真实类。两次计算应一致。

<!-- pagebreak -->

## 15 跟做四 传状态并检查反传边界

把一条样本沿时间分成两段。用第一段末状态继续第二段，再比较 detach 支路。用后半段得分求和作为探针，只观测早期输入的梯度。

```python
probe = x.detach().clone().requires_grad_()
_, h_mid = run(probe[:, :3])
right, _ = run(probe[:, 3:], h_mid)
cut, _ = run(probe[:, 3:], h_mid.detach())
assert torch.allclose(right, scores[:, 3:])
assert torch.equal(right, cut)
grad, = torch.autograd.grad(right.sum(), probe)
grad_cut, = torch.autograd.grad(cut.sum(), probe)
early = grad[:, :3].abs().sum()
early_cut = grad_cut[:, :3].abs().sum()
print('early gradient:', f'{early:.6f}', f'{early_cut:.6f}')
assert early > 0 and early_cut == 0
```

<!-- side -->

### 预期输出

连续分段与整段得分一致。detach 支路的前向得分也一致。普通支路对前三格输入的绝对梯度和约0.392614。detach 后为0。

### 做一个反例

把 right 的初始状态改为 None，再去看第一个断言，分段与整段一般不再相等。把 h_mid 放回去后重新运行。

<!-- pagebreak -->

## 16 跟做五 在一条序列上练习更新

追加最后一段。用同一个词的六个目标做60次整批更新，先观察训练循环能否把这条样本的得分对齐。这里的训练准确数用于检查程序。

```python
torch.set_num_threads(1)
opt = torch.optim.Adam([*weights, bh, by], lr=.04)
updates = 60
for _ in range(updates):
    opt.zero_grad()
    trained, _ = run(x)
    F.cross_entropy(trained.reshape(-1, size), targets).backward()
    opt.step()

with torch.no_grad():
    trained, _ = run(x)
    ce = F.cross_entropy(trained.reshape(-1, size), targets)
    predicted = ''.join(alphabet[i] for i in trained.argmax(-1)[0])
print('trained:', predicted, f'CE {ce:.6f}', f'PPL {math.exp(ce):.6f}')
```

<!-- side -->

### 如何读结果

默认从固定随机参数起步。训练后应还原六个标签 achine，训练困惑度约1.027141。这是在同一条训练样本上检查实现。

### 改训练预算

把 updates 从60改为5，重新从同样的初始化跑一次，对照预期输出 achiie 和约5.057377的训练困惑度。恢复60后，再使用下一页的完整实验入口。

<!-- pagebreak -->

## 17 运行完整实验与预算对照

进入项目根目录。缺少教材语料时，为第一条演示命令附加 --download。先跑默认120次更新。随后在同一起点跑20次。

```powershell
$env:PYTHONUTF8 = '1'
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$demo = 'lessons/ch08/04_recurrent_neural_networks.py'
& $py $demo --guided --record
& $py $demo --guided --updates 20
& $py tools/build_recurrent_figures.py
& $py tools/verify_recurrent_networks.py
```

默认会输出拼接差0、原书形状 (32,35,28)、初始 PPL 28.597170。120次更新的保留状态、重置状态分别为16/16和8/16。测试时切断已训练模型的状态也为8/16。改为20次后，保留状态仍答对16/16，测试交叉熵变为0.001225。

<!-- side -->

### 结果文件

--record 写 reports/ch08/8_4_metrics.json。修改 --updates 时省略 --record，保留默认基线。图表脚本根据默认指标重建五幅图。

### 核对工具

验证脚本检查矩阵等价、零状态梯度、隐藏状态与标签顺序、延迟任务的配对和分段传播。还会运行跟做代码与内存练习参考。

<!-- pagebreak -->

## 18 综合练习与教材回顾

打开 exercises/ch08/04_recurrent_neural_networks.py。依次填写八处 TODO，连接独热和错位标签、状态更新与堆叠、输出映射、展平和困惑度。在项目根目录运行。

```powershell
& $py exercises/ch08/04_recurrent_neural_networks.py
```

两条输入在第二步都读 b，打印的状态应符号相反，约 +0.428 与 −0.428。对照状态、得分和标签维度，再汇报同一步为什么会给不同结果，以及标签如何与得分对齐。

<!-- side -->

### 四道教材题的索引

第5页给每步输出的类别维度。第4页推导状态如何接上历史。第8页解释长链梯度。第11页从长依赖、效率和生成误差讨论语言模型的限制。

### 下一节

8.5「循环神经网络的从零开始实现」从教材 PDF 第335页、正文第317页开始。
