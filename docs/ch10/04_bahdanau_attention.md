# 10.4 Bahdanau 注意力

教材 PDF 第 417–422 页，正文第 399–404 页。第 6 页开始跟做。

## 01 把固定上下文换成逐步读取

9.7 对每个源句只保留末状态。长句或重排序时，目标不同位置需要访问不同源词，固定向量要同时承载所有细节。Bahdanau 注意力保留编码器各步输出 H_i，让解码器每步重新计算要读哪里。教材介绍的是循环解码器，与后面 Transformer 的解码器结构不同。

<!-- side -->

### 和上一节接上

选上一时刻解码器顶层隐态作为查询。源编码状态同时作为键和值。仍用源有效长度遮蔽填充。输出是一个上下文向量，后面再用它预测当前词。

<!-- pagebreak -->

## 02 按时刻写出解码依赖

在预测 y_t 前，已知解码状态 s_(t−1) 与上一词 y_(t−1)。对每个源位置，用加性函数得到 a(s_(t−1),H_i)，沿源轴 softmax，把 H_i 加权求和为 c_t。将 c_t 和上一词嵌入拼接后输入循环单元。更新 s_t 后，将它投影到目标词表。第一步上一词用 BOS。

训练时上一词是真实词，生成时用前一步预测。查询是旧状态，因此当前 y_t 尚未参与评分。源句可被完整查看，源 PAD 则不可读取。

<!-- side -->

### 形状核对

源 memory (B,S,64)，当前查询 (B,1,64)，每步权重 (B,1,S)，当前上下文 (B,1,64)。T 个查询的权重沿时间拼接为 (B,T,S)。LSTM 版本用 H 构造查询，递推仍传 H 和 C。

<!-- pagebreak -->

## 03 掩码与两段解码

编码器复用 9.6 的打包 RNN，以每句有效长度取得实际末态及整段输出。程序用末态初始化解码器状态。给定源和同一串教师前缀时，一次喂完与前 3 步、后 7 步续传结果一致。正式样本的注意力在源 PAD 处全为 0，所有有效查询行权重和为 1。

<!-- side -->

![一个生成示例的动态源位置权重](../../reports/ch10/figures/10_4_alignment.png)

以本机生成样例画图，横轴是源位置，纵轴是目标预测步。图用于诊断读取分布。单凭亮点无法证明词义匹配或因果解释。

<!-- pagebreak -->

## 04 同一任务上比较四种解码

复用 9.7 的 8,192/512/512 短句、词表与固定采样。单线程 CPU，B=64、10 步、Adam 0.008、裁剪阈值 1、各 320 更新。验证 PPL 用全部 512 句，生成 BLEU-2 用固定 128 句。

| 模型 | 验证 PPL | 句均 BLEU-2 |
| --- | --- | --- |
| 加性 GRU | 10.4762 | 0.1553 |
| 固定上下文 GRU | 12.1448 | 0.1163 |
| 加性 LSTM | 11.0409 | 0.1177 |
| 点积 GRU | 11.7888 | 0.1325 |

<!-- side -->

![四种解码的验证与时间比较](../../reports/ch10/figures/10_4_training.png)

加性 GRU 预先指定为测试模型，512 句测试 PPL≈10.2094、句均 BLEU-2≈0.1632，单参考精确匹配 1/512。四个配置用于短句上的学习对照。

<!-- pagebreak -->

## 05 测量替换评分函数的代价

加性 GRU 373,890 参数，点积 GRU 365,634 参数。当前点积直接在同宽隐态上比较，用同一端到端训练协议测得训练循环约 6.33 秒，加性 GRU 约 7.18 秒，加性 LSTM 约 8.08 秒，固定 GRU 约 4.60 秒。差值受循环调度、内核和负载影响。时间只用于当前实现对比。

<!-- side -->

### 读结果时分清变量

点积组改变评分函数和相应参数量。LSTM 组增加了细胞状态和门。教材两题可先看现有对照，再用相同数据与预算复跑。若换设备，应重新记录预热和耗时。

<!-- pagebreak -->

## 06 跟做一 构造三步源记忆

在项目根目录新建 `tmp/ch10_4_follow.py`，按页依次追加 Python 代码，每加一段运行一次。

从人工二维序列开始，让查询偏向第一个键。

```python
import torch
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from lessons.ch10.attention import scaled_dot

memory = torch.tensor([[[2., 0.], [0., 3.], [9., 9.]]])
valid = torch.tensor([[[True, True, False]]])
query = torch.tensor([[[2., 0.]]])
context, weight = scaled_dot(query, memory, memory, valid)
print(context.shape, weight.round(decimals=4).tolist())
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch10_4_follow.py
```

上下文为 (1,1,2)，权重约 [0.9442,0.0558,0]。把第三格放开，再看很大的填充值怎样劫持读取。恢复后继续。

<!-- pagebreak -->

## 07 跟做二 换查询看重新汇聚

保持源表示和掩码不动，模拟解码状态随输出词变化。

```python
query2 = torch.tensor([[[0., 2.]]])
new_context, new_weight = scaled_dot(query2, memory, memory, valid)
print(weight.argmax(-1).item(), new_weight.argmax(-1).item())
print(torch.allclose(context, new_context))
```

<!-- side -->

最强位置由 0 变 1，比较为 False。动态上下文的变化来自查询，同一源句无需再编码一次。

<!-- pagebreak -->

## 08 跟做三 用真实解码接口核对续传

建立随机小模型，输入一条带 EOS 与 PAD 的源句。

```python
from importlib import import_module
from lessons.ch09.translation_model import Config

Model = import_module("lessons.ch10.04_bahdanau_attention").AttentiveSeq2Seq
net = Model(Config(10, 11, encoder_hidden=8, decoder_hidden=8))
state = net.start(torch.tensor([[4, 3, 1]]), torch.tensor([2]))
decoder_ids = torch.tensor([[2, 5]])
whole, _, a = net.decoder.decode(decoder_ids, state)
first, carry = net.decoder(decoder_ids[:, :1], state)
last, _ = net.decoder(decoder_ids[:, 1:], carry)
print(a.shape, torch.allclose(whole, torch.cat((first, last), 1)))
```

<!-- side -->

预期 (1,2,3) 与 True。把 carry 换回 state，整段与分段通常不再相同。

<!-- pagebreak -->

## 09 正式复现与练习

在项目根目录执行以下命令，或在 VS Code 选择本节任务。英法数据缺失时在演示命令加 `--download`。去掉 `--guided` 查看完整 JSON，重写正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch10/04_bahdanau_attention.py --guided
& $py exercises/ch10/04_bahdanau_attention.py
```

打开演示的 cases，把 dot_gru 的学习率临时改为 0.004，记录同 320 更新的验证 PPL 和训练秒数，再恢复。

<!-- side -->

### 集中反馈

完成八处 TODO。结合教材两题分别报告 GRU/LSTM 和加性/点积的比较条件、参数量、验证结果和耗时。
