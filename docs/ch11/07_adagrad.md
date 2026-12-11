# 11.7 AdaGrad 算法

教材 PDF 第 494–499 页，正文第 476–481 页。第 5 页开始跟做。

## 01 同一全局率如何照顾稀疏坐标

标准 SGD 用相同 η 乘各坐标梯度。在稀疏词或特征中，一些坐标很久才更新一次，另一些几乎每步更新。AdaGrad 让每个参数自己累加平方梯度 s_t=s_(t−1)+g_t²，再用 Δ=ηg_t/(√s_t+ε)。频繁坐标分母长得快，罕见坐标保留较大局部系数。ε 避免零除；教材在根号内放 ε，本项目用 PyTorch 的根号外口径核对。

<!-- side -->

![累加平方对稀疏坐标的影响](../../reports/ch11/figures/11_7_sparse.png)

固定率 0.3，两个坐标分别每步出现或仅第 8/16 步出现。第 16 步累加为 16 和 2，对应增量约 0.075 和 0.212。

<!-- pagebreak -->

## 02 对角方法为什么受坐标旋转影响

正交 U 保持欧氏范数，因为 U^TU=I，所以 ||c−δ||_2=||Uc−Uδ||_2。AdaGrad 对 g 的各坐标分别平方并放进对角矩阵，这一步不随旋转等价。二次目标的本机 100 步末损失在轴对齐约 0.01615，旋转 45° 后约 0.58859。两组初值也按同一角度旋转。

<!-- side -->

![AdaGrad 的轴对齐与旋转曲线](../../reports/ch11/figures/11_7_rotation.png)

旋转改变坐标之间的耦合。可尝试手工选主轴，也可使用更昂贵的全矩阵预条件。

<!-- pagebreak -->

## 03 用圆盘估计对角预条件的谱

若 Mv=λv，挑 |v_j| 最大的坐标，移项得 (λ−M_jj)v_j=∑_(k≠j) M_jk v_k。除以 |v_j| 并用最大性，得距离不超过该行非对角绝对和。用 D=diag(M) 的平方根逆在左右缩放正对角 M，规范后对角为 1。若最大行半径 r<1，实谱在 [1−r,1+r]，正定时给条件数上界。

本机制定 3×3 正定例，条件数从约 10.41 降到 2.02。强耦合也可能让圆盘半径很大，具体效果需另验。

<!-- side -->

### 减慢衰减的思路

s 是单调不减。可用折扣、滑动窗口、累加幂次或有界累加设计，需验证新的稳定性。下一节用指数折扣实现有限记忆。

<!-- pagebreak -->

## 04 用一个回归和一个图像短训练核对

Airfoil 250 步、B=32，率 0.3 的验证 MSE 0.44280，指定测试 0.49644；率 0.05 的验证 0.44301，SGD 对照 0.44310。固定梯度的 12 步内置/手写一致。

复用第 6.6 节划分的 Fashion-MNIST，取类平衡训练 1,600、验证 600 张，轻量 LeNet 使用批量 128，共 4 轮 52 次更新。AdaGrad 率 0.03，验证准确率 70.5%。

<!-- side -->

### 独立评分条件

图像是短预算验证子集。它用交叉熵与准确率，回归用标准化 MSE。两者都报告算子参数与训练预算。

<!-- pagebreak -->

## 05 跟做一 按坐标计算历史

在项目根目录新建 `tmp/ch11_7_follow.py`，把下面三段 Python 依次追加，每次追加后运行。

给频繁坐标连续四次梯度，罕见坐标到末次出现。

```python
import torch
s = torch.zeros(2)
for t in range(1, 5):
    g = torch.tensor([1., float(t == 4)])
    s += g.square()
step = .3 * g / (s.sqrt() + 1e-8)
print(s.tolist(), step.tolist())
```

<!-- side -->

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py tmp/ch11_7_follow.py
```

预期累加 [4,1]，增量 [0.15,0.3]。将第二坐标改成每步出现，两个增量才相同。

<!-- pagebreak -->

## 06 跟做二 对角缩放让主对角为一

先计算规范化矩阵的对角项。

```python
m = torch.tensor([[9., 1.], [1., 4.]])
d = m.diag().rsqrt()
norm = d[:, None] * m * d
print(norm.round(decimals=4).tolist())
```

<!-- side -->

预期对角都是 1，非对角约 0.1667。两特征值分别在以 1 为中心的行半径范围内。

<!-- pagebreak -->

## 07 跟做三 检查正交变换保留长度

旋转一个向量再比较范数。

```python
u = torch.tensor([[1., -1.], [1., 1.]]) / (2**.5)
v = torch.tensor([3., 4.])
print(round(float(v.norm()), 6), round(float((u @ v).norm()), 6))
```

<!-- side -->

两者均为 5。若将 u 再乘 2，正交性失效，长度翻倍。

<!-- pagebreak -->

## 08 正式复现与练习

在项目根目录执行，或在 VS Code 选择本节任务。缺少 Airfoil 文件时加 `--download`。去掉 `--guided` 可查看详细 JSON。临时改参时保留原始记录，需重建正式记录时再加 `--record`。

```text
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $py lessons/ch11/07_adagrad.py --guided
& $py exercises/ch11/07_adagrad.py
```

在演示里将稀疏梯度的出现时间改成第 4、8、12、16 步，核对第 16 步的增量，再恢复。

<!-- side -->

### 集中反馈

完成八处 TODO。教材六题覆盖正交保持长度、45° 旋转、圆盘证明和预条件、Fashion-MNIST 短训及减慢步长衰减。
