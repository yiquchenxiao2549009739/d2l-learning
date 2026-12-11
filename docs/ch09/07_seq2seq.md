# 9.7 序列到序列学习（seq2seq）

教材 PDF 第 384–395 页，正文第 366–377 页。覆盖 9.7.1–9.7.6 和六道教材题。

## 01 让模型学习翻译的条件概率

9.5 准备了已配对的短句和两张词表。9.6 将长度可变的源句变成固定上下文。现在用真实目标句给整个编解码器提供训练信号。对每个目标位置 t，模型估计 P(y_t｜源句, y_before_t)。句子概率为这些条件概率的乘积，训练转为最小化每个有效词元的负对数概率。

EOS 是目标的一部分。比如目标为 va、!、EOS，训练也要为 EOS 提供一次标签。生成从 BOS 开始，读取 EOS 或达到最大步数后停止。初始状态由源句决定，因此换一句源文本，即使 BOS 相同，第一步分布也会改变。

<!-- side -->

### 从原理到复现

第 2 页串起编码与解码形状；第 3–4 页讲移位、损失和掩码；第 5–7 页看正式结果和指标；第 8–11 页四段操作；第 12 页完成完整实验与教材练习。

9.8 直接读取本节训练的 GRU 检查点，保持模型权重固定，单独比较翻译搜索策略。

<!-- pagebreak -->

## 02 序列状态与固定上下文

源索引矩阵 (B,S) 经源嵌入和打包 GRU 后，取顶层末状态 c=(B,64)。它一方面用来初始化解码器，另一方面与每个已给定目标词的 48 维嵌入拼接，得到 112 维输入。在每一目标步，解码 GRU 用旧状态和这个输入得到 H，最后接 Linear 输出 2,082 个未归一化分数。

在这个实现中目标解码器是单向。训练时可以一次提交所有的目标前缀，循环在内部仍逐步更新，每步只能访问到当前位置为止。源和目标各有嵌入参数，两侧词表大小不同。源 PAD 已由 9.6 的打包逻辑排除。

<!-- side -->

### 当模型尺寸变化

宽度改变会同时影响循环核、上下文和输出层。若只改一个模块的隐宽、层数或类型，需像 9.6 一样显式桥接。换成 LSTM 时，编码与解码一起传 H/C，固定 context 仍取最后一层 H。

这组基线没有为每个目标词分别选择源位置，后续注意力会扩展这一点。

<!-- pagebreak -->

## 03 从右移理解强制教学

假设真实目标为 [va, !, EOS, PAD]。把 BOS 放到前面，去掉目标最后一格，形成 [BOS, va, !, EOS]。因此第 0 步读 BOS 预测 va，第 1 步读真 va 预测 !，第 2 步读真 ! 预测 EOS，最后一格目标为 PAD。

强制教学让每个训练位置条件于真实前缀，便于将 logits 整体计算。预测时要送回自己选出的上一词。训练和推理上下文不同，会出现早期错误影响后面词元的问题。全程用贪心预测反馈是一项对照。硬 argmax 选词没有可用的梯度，损失仍通过各步 logits 与递推状态反传。

<!-- side -->

### 对齐检查

| 接口 | 形状 |
| --- | --- |
| 目标输入和真实标签 | (B,T) |
| 解码输出 logits | (B,T,V_t) |
| 每位置损失 | (B,T) |
| 有效位置 | (B,T) 布尔 |

调试时打印两行同一个样本。若输入直接等于标签，模型会在当前位置读到自己要预测的答案。

<!-- pagebreak -->

## 04 跨批比较要选择同一个分母

对每个位置先算交叉熵，再乘遮蔽。设 M[b,t] 为 t 小于有效长度时等于 1，实际损失为 sum(M×CE)/sum(M)。这样每个有效词元等权，EOS 仍得分，PAD 不贡献梯度。验证和测试按总有效词元数归一化，PPL=exp(CE)。

教材的示意实现用每个固定宽度上的平均再做聚合。本项目先累加有效词元损失，再用有效数作统一分母，便于直接解释跨批困惑度。程序在人工 2×3×3 logits 上独立提取三个有效位置做交叉熵，得到有效 CE≈0.611917。全六格平均为 0.814964，遮蔽后无效位置的梯度为 0。

<!-- side -->

### 取消掩码时看什么

不遮蔽组的训练目标包括 PAD，最后 80 步对 51,200 格计分。其余组按相同采样索引保留 31,597 个目标。训练 CE 分母不同，因此验证统一使用有效位置，比较生成时统一禁用 BOS/PAD。

<!-- pagebreak -->

## 05 正式训练的五种配置

沿用 8,192/512/512 切分。CPU 单线程，Adam 0.008，批量 64，梯度范数阈值 1，固定随机种子、采样索引与 320 次更新（20,480 次样本抽取，可重复）。基线用 64 隐单元和教师前缀。其余组各改变表中所示因素，验证 PPL 用 512 句，生成对照用固定首 128 句。

| 配置 | 验证 PPL | 句均 BLEU-2 |
| --- | --- |
| GRU 基线 | 12.1448 | 0.1163 |
| 不遮蔽 | 11.9285 | 0.1480 |
| 预测反馈训练 | 23.8577 | 0.1297 |
| LSTM | 12.3518 | 0.1190 |
| 隐宽 96 的 GRU | 10.0690 | 0.1941 |

<!-- side -->

![五种方案的有效词元验证困惑度](../../reports/ch09/figures/9_7_ppl.png)

较宽模型在本预算下验证表现较好，参数也更多。取消遮蔽在这次验证上小幅改善，仍会让优化目标包含无语义的 PAD。预测反馈下有更多错误前缀，训练目标与推理协议的关系须结合生成指标判断。

<!-- pagebreak -->

## 06 从逐词预测到句级 BLEU

生成先编码源，再从 BOS 预测。每步选概率最大的允许词元，输入下一步，遇 EOS 停。记录输出时删去 EOS，BLEU 与原始目标词元比较。这里用教材式句级 BLEU-2，分别算单词与二元短语的截断精度 p1、p2。某个 n 元组的匹配数不超过参考出现次数。

令候选长 Lp、参考长 Lr，长度惩罚为 exp(min(0,1−Lr/Lp))。分数为惩罚乘 p1 的 1/2 次方与 p2 的 1/4 次方。短于两词或没有二元命中时记零，无平滑，最后对句取平均。正式验证一源多译时只按配对参考评分，其他合理译文可能得分偏低。

<!-- side -->

![相同验证短句上的生成 BLEU-2](../../reports/ch09/figures/9_7_bleu.png)

预先指定 GRU 基线读取测试，PPL≈11.9092，512 个配对样本的句均 BLEU-2≈0.1254，完整精确匹配为 0。英文 he is at home . 得到 il est en train de toi .，开头匹配仍可能语义错误。

<!-- pagebreak -->

## 07 如何解释结果与改解码器

PPL 用真实历史评分每个目标词。生成 BLEU 用模型自己的历史，遇 EOS 停止，再比较一条参考。两个指标测量不同环节。较低的验证 PPL 不能单独说明翻译准确，样例中缺词、语序错误和过早停止都值得检查。

当前输出用线性层把 H 映射到所有目标词元。可加一层非线性读出，或在维度对齐后与目标嵌入共享权重。词表非常大时可探索分层输出，需评估速度与效果。条件仍是每个目标位置对应一个有效的词元分布。

<!-- side -->

### 建议记录的四列

把每次改动、验证 PPL、句均 BLEU-2 和一个失败例写在一起。比较 T=10 的短句基准时，指出训练只用短句以及单参考的限制。需要延长输入输出时，须同时重看数据筛选、位置上限与训练预算。

完整记录会把 GRU 检查点写到本机的 artifacts 目录。9.8 读取这份检查点来比较束宽。

<!-- pagebreak -->

## 08 跟做一：将标签移一格

新建 `tmp/seq2seq_follow.py`，按页追加四段代码。用两条人工目标演示 BOS、EOS 和 PAD 的位置。

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import torch
from lessons.ch09.translation_model import teacher_inputs

target = torch.tensor([[4, 5, 3, 1], [6, 3, 1, 1]])
lengths = torch.tensor([3, 2])
decoder_input = teacher_inputs(target)
print(decoder_input.tolist())
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/seq2seq_follow.py
```

预期 [[2,4,5,3],[2,6,3,1]]。EOS=3 在目标里会被评分。输入包含 EOS 的后继位置若对应 PAD，则在计算损失时遮蔽。

<!-- pagebreak -->

## 09 跟做二：看填充位的梯度

用小 logits 阵列模拟模型输出。反传后检查最后一位置在首句是 PAD，所以梯度向量全零。

```python
from lessons.ch09.translation_model import sequence_loss

torch.manual_seed(97)
scores = torch.randn(2, 4, 8, requires_grad=True)
total, count = sequence_loss(scores, target, lengths)
(total / count).backward()
print(int(count), float(scores.grad[0, 3].abs().sum()))
```

<!-- side -->

预期 5 和 0。改成 `mask=False`，计入 8 个位置，最后位置梯度一般非零。平均后的尺度也随之改变。恢复后再做正式对照。

<!-- pagebreak -->

## 10 跟做三：用同一解码器做自由生成

让未经训练的模型在两句源索引上跑教师输入与自由生成，仅核对形状。文档中的正式 BLEU 来自后续训练。

```python
from lessons.ch09.translation_model import Config, Seq2Seq, greedy

model = Seq2Seq(Config(9, 8))
src = torch.tensor([[4, 5, 3, 1], [7, 3, 1, 1]])
logits = model(src, lengths, decoder_input)
out = greedy(model.eval(), src, lengths, 3)
print(logits.shape, out.shape[0], out.shape[1] <= 3)
```

<!-- side -->

预期 (2,4,8)、2、True。改最后参数为 1，输出必有一列。生成只有选出来的索引，训练 logits 则包含每个词的分数。

<!-- pagebreak -->

## 11 跟做四：看长度惩罚和重复裁剪

手算两个简单的词序列比较，再用本节函数核对。参考由三个词组成。

```python
from importlib import import_module
bleu = import_module("lessons.ch09.07_seq2seq").sentence_bleu

reference = ["va", "avec", "moi"]
print(bleu(reference, reference))
print(bleu(["va", "avec"], reference))
print(bleu(["va", "va", "va"], reference))
```

<!-- side -->

预期 1、约 0.60653、0。第二行都匹配但较短，只有长度惩罚。第三行没有匹配二元组，重复 va 也只能按参考中的一次计入单词精度。

<!-- pagebreak -->

## 12 正式复现与综合练习

在根目录运行。首次缺语料可加 `--download`，流程检查可加 `--quick`。正式加 `--record` 写 JSON 和 GRU 检查点。改参数对照时去掉 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch09/07_seq2seq.py --guided --record
& $py exercises/ch09/07_seq2seq.py
```

若试习题 1，在 `cases` 里只把较宽 GRU 的 lr 改成 0.004。用同样 320 更新，记录验证 PPL 与生成 BLEU，再恢复原值。完整文本与分项看无 `--guided` 的 JSON。

<!-- side -->

### 教材六题集中反馈

完成八处 TODO。结合表中试验解释调参、取消遮蔽、预测反馈与 LSTM 结果；结合 9.6 的代码解释层数/宽度桥接；画一种替代输出层并标出维度。用一个样例说明指标与人读译文为什么会有差异。

接下来保持本节模型固定，比较如何从同一分布里搜索译文。
