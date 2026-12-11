# 11.10 Adam 算法

教材 PDF 第 506–510 页，正文第 488–492 页。第 6 页开始跟做。

## 01 把方向平均与尺度统计放入同一步

Adam 用一阶矩 m=β_1m_prev+(1−β_1)g 与二阶矩 v=β_2v_prev+(1−β_2)g²。前者跟踪方向，后者跟踪未中心化的平方尺度。从零启动时，除以 1−β_1^t 和 1−β_2^t 得到校正值，再令 Δ=ηm_hat/(√v_hat+ε)。常见 β_1=0.9、β_2=0.999，本项目沿用 PyTorch 的 ε 位置。

<!-- side -->

### 和上一节的差别

Adadelta 分子是过去增量的 RMS。Adam 的分子是有符号的梯度均值，对梯度方向做平滑。参数自身要记住每一步的状态和计数。

<!-- pagebreak -->

## 02 偏差校正如何推出来

零初值时指数历史系数和只有 1−β^t。对常均值梯度，m 的期望也缩小了该系数。以固定 g=2 为例第一步 m=0.2，校正后得到 2。平方历史独立用自己的 β_2 计算。校正是对早期权重总量的调整，梯度分布改变时仍是近期的加权平均。

一种等价写法直接维护校正后的 m_hat：用增益 a_t=(1−β)/(1−β^t)，递推 m_hat_t=(1−a_t)m_hat_prev+a_t g。v_hat 同样对 g² 使用自己的增益。

<!-- side -->

![早期未校正与校正后的同一梯度序列](../../reports/ch11/figures/11_10_bias.png)

因为 a_1=1，第一步直接用实际观察。避免在分母使用 t=0。

<!-- pagebreak -->

## 03 手写与框架的真实训练验证

Airfoil B=32、250 步、同一初始化。Adam 率 0.03 的验证/指定测试 MSE 为 0.45822/0.50468。率 0.008 验证约 0.44545，率 0.08 验证约 0.46241。相同预算 Yogi 率 0.03 的验证约 0.45748；它还使用不同 ε，不能单独归因给二阶矩更新。

12 步固定双精度梯度与内置 Adam 对齐。接近最优时若常数 η 仍较大，噪声会引起持续波动。配合衰减可以缩小晚期更新，但是否收敛仍依赖目标与假设。

<!-- side -->

### 单组与多组参数

工程优化器为不同张量、参数组保留各自状态。保存检查点要保存优化器及训练步数，否则续训的方向、尺度和调度阶段会跳变。

<!-- pagebreak -->

## 04 Yogi 怎样改变二阶状态

Adam 的平方 EMA 改变量为 (1−β_2)(g²−v)。Yogi 用 (1−β_2) g² sign(g²−v) 代替差值。新平方低于历史时，下降量由当前平方控制，较小梯度不容易一下抹掉历史。它改变的是尺度，方向项和示例里的偏差校正保持一致。

<!-- side -->

### 公式的适用范围

教材使用经验式 Yogi 更新并建议更好的大批初值。此处实现用于有限步的明确算例。反例不构成 Yogi 普遍收敛保证。

<!-- pagebreak -->

## 05 一个能在终端直接复核的反例

在区间 [−1,1] 周期使用线性损失，其梯度依次为 4、−1、−1；平均梯度为 2/3，时间平均目标最小在 −1。用相同步长 0.1/√t、β_1=0、β_2=0.1、ε=0.001，并对每步做区间裁剪。3,000 步后 Adam 在 +1，Yogi 约 −0.99891。这个 Adam 轨迹未趋向平均目标的正确边界。

<!-- side -->

![同一周期梯度下的 Adam 与 Yogi](../../reports/ch11/figures/11_10_yogi.png)

两种规则均有限制参数范围，因此这里的失败是走向错误边界。不要把有界反例读成参数绝对值无限增大。

<!-- pagebreak -->

## 06 跟做一 观察第一步的偏差校正

在项目根目录新建 `tmp/ch11_10_follow.py`，把下面三段 Python 依次追加，每次追加后运行。

设固定标量梯度 g=2。

```python
import torch
g = torch.tensor(2.)
m = (1 - .9) * g
v = (1 - .999) * g.square()
print(float(m), float(m / (1 - .9)))
print(float(v / (1 - .999)))
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch11_10_follow.py
```

预期约 0.2、2 和 4。带校正时第一步不取决于先验零历史的大小。

<!-- pagebreak -->

## 07 跟做二 用直接增益写等价更新

比较一阶历史从零初始化的两种写法。

```python
beta = .9
raw = direct = 0.
for t, value in enumerate((2., -1., .5), 1):
    raw = beta * raw + (1 - beta) * value
    gain = (1 - beta) / (1 - beta**t)
    direct = (1 - gain) * direct + gain * value
print(round(raw / (1 - beta**3), 6), round(direct, 6))
```

<!-- side -->

两值相同。用 g² 替换 value 并改 β 可同样验证二阶矩。

<!-- pagebreak -->

## 08 跟做三 验证反例的平均梯度

先算目标的方向，再读两条最终轨迹。

```python
import json
from pathlib import Path
j = json.loads(Path("reports/ch11/11_10_metrics.json").read_text(encoding="utf8"))
r = j["counterexample"]
print(sum(r["sequence"]) / len(r["sequence"]))
print([round(v[-1]["position"], 5) for v in r["paths"].values()])
```

<!-- side -->

预期 2/3、[1.0,−0.99891]。只有看清每种二阶历史才知道同一原始梯度序列会如何改变。

<!-- pagebreak -->

## 09 正式复现与练习

在项目根目录执行，或在 VS Code 选择本节任务。缺少 Airfoil 文件时加 `--download`。去掉 `--guided` 可查看详细 JSON。临时改参时保留原始记录，需重建正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch11/10_adam.py --guided
& $py exercises/ch11/10_adam.py
```

修改 counterexample 的周期首项或 β_2，只改一个因素。保留原来断言作为基准，可临时打印新末值对照，结束后恢复。

<!-- side -->

### 集中反馈

完成八处 TODO，教材四题覆盖调率、等价偏差校正、晚期衰减、构造并解释 Adam/Yogi 的有限回合反例。
