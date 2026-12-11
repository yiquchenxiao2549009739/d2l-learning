# 9.6 编码器-解码器架构

教材 PDF 第 382–384 页，正文第 364–366 页。覆盖 9.6.1–9.6.3 和两道教材题。

## 01 将输入与输出的时钟分开

把 9.5 的一个批次写成 X、X_len、Y、Y_len。源句例如 5 个有效词元，目标句可能有 7 个。翻译模型先读完源句形成表示，再从 BOS 开始一步步预测目标词直到 EOS。输入长度和输出长度由各自的序列决定。

编码器负责把源输入转换成解码器能用的表示。解码器以这个表示为条件，另外维护自己的时间状态。设固定上下文 c=Encoder(X)，链式法则将 P(Y｜X) 分解为各步 P(y_t｜y_before_t,c) 的乘积。这使一个模型可处理不同长度的输入输出。

<!-- side -->

### 连接 9.4 与 9.5

源句在整个翻译开始时已给定，因此编码器可以使用双向表示。目标前缀在生成时逐步出现，解码器的词元递推须保持因果。本项目的基础实现先用单向编码器，便于逐步核对状态。

第 2–4 页定义接口与桥接，第 5–8 页搭小例子，第 9 页复现。

<!-- pagebreak -->

## 02 编码器怎样处理带填充的源句

`Encoder.forward` 接收源词元索引 (B,S) 和长度 (B,)；嵌入后成为 (B,S,E)，打包成只在有效位置更新的序列。第 b 行最后一个真实词元是 EOS，对应索引 lengths[b]−1。循环层可返回整个时间序列 memory (B,S,H_e)，也返回各层最终状态 (L_e,B,H_e)。

本节用顶层的最后有效状态作为整个源句的固定上下文 c，形状 (B,H_e)。单向 GRU 的末态已经对准每一行自己的结尾。若只取密集输出的最后数组切片，较短句会额外通过 PAD 时间步，即使 PAD 的嵌入为零，含偏置的循环更新仍会改变状态。

<!-- side -->

### 核对的两个索引

- 使用打包时，`memory[batch_ids,lengths-1]` 等于顶层每句末态。
- 使用截取的位置需按每个样本的真实长度来取，批宽只是容器的大小。

程序在原矩阵右侧再加两格 PAD，验证上下文不变。源端有效长度该在打包前给到编码器，不能等到损失里才处理。

<!-- pagebreak -->

## 03 桥接状态与固定上下文

解码器先将编码状态变为自己的初态，再在每一步拼接上一个目标词的嵌入和固定 c。若 E 为嵌入宽，输入最后维为 E+H_e。解码器生成当前 H_d，线性层转成目标词表 V_t 个 logits。序列宽为 T 时输出 (B,T,V_t)。

同类型、同层数、同宽度可直接传状态。宽度、层数或单元类型不同，需要显式桥接。GRU 到 LSTM 本实验把编码顶层 H 投影成解码器每层的 H 和 C 两个块。LSTM 到 GRU 则拼编码顶层 H/C 后投影。用学习到的映射时，梯度可以从目标损失进到桥接层再到编码器。

<!-- side -->

![三个接口的状态元素数量](../../reports/ch09/figures/9_6_interface.png)

人工样本 B=3，H_e=8，输出宽 T=4，V_t=13。直接桥接的 H 是 (1,3,8)。GRU 到两层 LSTM 得两个 (2,3,6)。LSTM 到 GRU 得 (1,3,5)。输出均为 (3,4,13)。

<!-- pagebreak -->

## 04 连接两个模块后怎样核对

`Seq2Seq.start` 先编码，再初始化解码状态。解码状态包括固定 context 与可更新 hidden。训练可把整个已知目标前缀一次传进前向函数；逐词推断调用同一个解码器，保存每步新状态并接入上次预测。每一条源句只需编码一次。

三种接口都检查额外源 PAD 与分段解码，比较整段和前两步、后两步拼接的数值。人工标签有效数为 9；对平均目标损失反传后，编码端嵌入梯度范数分别约 0.01787、0.00247、0.01517。本实验验证计算图连通性，未比较三种结构的翻译质量。

<!-- side -->

### 为什么可以异构

接口匹配的条件是形状、含义与训练可用性。CNN 编图像后可接 RNN 生成描述，音频编码器可以接文字解码器。源内容需要保留更细的位置信息时，固定向量会形成瓶颈。第 10 章将引出逐步读取源序列表示的注意力机制。

<!-- pagebreak -->

## 05 跟做一：构造源批次与编码上下文

新建 `tmp/encdec_follow.py`。用两个不同有效长度的源句和一个宽 8 的 GRU 编码器。

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import torch
from lessons.ch09.translation_model import Config, Seq2Seq

torch.manual_seed(96)
x = torch.tensor([[4, 5, 3, 1], [6, 3, 1, 1]])
valid = torch.tensor([3, 2])
model = Seq2Seq(Config(12, 13, encoder_hidden=8, decoder_hidden=8))
encoded = model.encoder(x, valid)
print(encoded.memory.shape, encoded.hidden.shape)
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/encdec_follow.py
```

预期 memory (2,4,8)，hidden (1,2,8)。换成不同的源长度时，memory 的容器宽度依然是 4。恢复 valid 后继续。

<!-- pagebreak -->

## 06 跟做二：检查末态用的是最后真实位置

用两行各自的长度取输出位置，随后人为在右侧增加两列 PAD 对比上下文。

```python
pos = encoded.memory[torch.arange(2), valid - 1]
extra = torch.cat((x, torch.ones(2, 2, dtype=x.dtype)), dim=1)
context = model.start(x, valid).context
print(torch.allclose(pos, context))
print(torch.allclose(model.start(extra, valid).context, context))
```

<!-- side -->

预期两个 True。将 pos 临时换成 `encoded.memory[:, -1]`，第一项应变 False。这个例子的两句都比容器短。

<!-- pagebreak -->

## 07 跟做三：改变解码器类型和尺寸

把编码端保持为宽 8 的 GRU，目标端换成两层宽 6 的 LSTM，检查 H、C 以及固定上下文形状。

```python
cfg = Config(12, 13, encoder_hidden=8, decoder_hidden=6,
             decoder_layers=2, decoder_cell="lstm")
other = Seq2Seq(cfg)
state = other.start(x, valid)
h, c = state.hidden
print(h.shape, c.shape, state.context.shape)
```

<!-- side -->

预期 (2,2,6)、(2,2,6)、(2,8)。将 decoder_layers 改为 3，两种状态的第一轴都应变成 3，context 仍是 8。继续前恢复。

<!-- pagebreak -->

## 08 跟做四：一次运行与续传

设一段已给定的目标前缀，用整段和单步后续传的方式计算相同 logits。

```python
decoder_input = torch.tensor([[2, 7, 4], [2, 8, 9]])
whole, _ = other.decoder(decoder_input, state)
head, carry = other.decoder(decoder_input[:, :1], state)
tail, _ = other.decoder(decoder_input[:, 1:], carry)
print(whole.shape, torch.allclose(whole, torch.cat((head, tail), 1)))
```

<!-- side -->

预期 (2,3,13) 与 True。把 tail 的初态改回 state 会丢掉第一词的信息，比较通常变 False。这里用 `:1` 保留时间轴，单写 `[:,0]` 会少一轴。

<!-- pagebreak -->

## 09 正式复现与综合练习

本节主程序使用人工索引，可以直接跑，无需等正式语料。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch09/06_encoder_decoder.py --guided
& $py exercises/ch09/06_encoder_decoder.py
```

将 `experiment` 里的 `gru_to_lstm` 解码层数从 2 改为 3，预测两个末状态形状后重跑。不改变词表大小时 logits 的最后一轴保持 13。比较完成后恢复。

<!-- side -->

补完八处 TODO，再回答两道教材题。画出一个异构编码器/解码器的数据流，标明从哪种表示桥接到哪种状态。选择一个机器翻译以外任务，写明输入序列、输出序列、损失目标和什么时候停止生成。

下一节在英法短句上训练整个接口。
