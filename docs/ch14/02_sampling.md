# 14.2 近似训练

教材 PDF 第 672-675 页，正文第 654-657 页。[图解实验](../../reports/ch14/index.html#s2) · [程序](../../lessons/ch14/02_sampling.py) · [PDF](<../../output/pdf/14.2-近似训练-实验手册.pdf>) · [复现条件](../../reports/ch14/verification.md)

## 01 词表有四十万行，能只算几个分数吗？

上节计算 milk 的概率时，分母需要五个词的分数。词表一大，光算分母就很费力。先保留确实见过的 like 和 milk，再抽取少数噪声词，改问每一对看起来像不像真实邻居。

负采样把一个词表分类问题改成几次二分类。真实词对标 1，噪声词对标 0。每个点积分别通过 sigmoid 得到一个二分类概率。它们可以同时很大，彼此不需要加起来等于 1。

### 每一项都只看自己的标签

| 词对 | 希望的方向 |
| --- | --- |
| like 与 milk | 真实邻居，分数往上 |
| like 与 trains | 噪声词对，分数往下 |
| like 与 rails | 噪声词对，分数往下 |

<!-- side -->

### 为什么噪声词得 0 分还要受罚

当 rails 的分数为 0 时，sigmoid(0)=0.5。它的标签是 0，所以正确一侧的概率为 1−0.5=0.5。损失 −ln(0.5) 约为 0.693。若分数降到 −2，正确一侧约为 0.881，损失降至 0.127。

教材还讲层序 softmax。把词放在二叉树叶子上，沿根到叶的路径逐次二选一，概率相乘。树若平衡，词表从 8 个词翻倍为 16 个词，路径只需从 3 步增至 4 步。负采样则直接学习区分数据与噪声。

<!-- pagebreak -->

## 02 把“预测为邻居”和“预测正确”分开

![沿用 like 的分数，手动指定两次噪声抽样，方便手算。下节才按词频随机抽样。](../../reports/ch14/figures/14_2.png)

milk 的 88.1% 和 trains 的 11.9% 看起来相反，损失却都约为 0.127。前者应该判真，后者应该判假。最难判断的是 rails。

<!-- side -->

### 把原始得分交给损失函数

```python
labels = torch.zeros_like(scores)
labels[0] = 1
terms = F.binary_cross_entropy_with_logits(
    scores, labels, reduction="none")
loss = terms.sum()
```

zeros_like 建一份同形状的零标签，首项改为 1。函数名里的 logits 表示输入原始分数，函数内部会稳定地处理 sigmoid。

reduction 设为 none 会保留每一项，便于看出哪个词贡献最大。程序再用概率手算一次核对总和。

<!-- pagebreak -->

## 03 去掉一个得分为零的负例

打开 `lessons/ch14/02_sampling.py`，在项目根目录的 PowerShell 中执行前两行。看完图后再运行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch14/02_sampling.py --guided
& $py lessons/ch14/02_sampling.py --negatives 1
```

先记下总损失约 0.947。去掉 rails 后，核对剩余两项的高度是否变化。

### 随堂练习

两对词各自预测为真邻居的概率都是 0.8。两项概率之和需要强制等于 1 吗？需要填 1，否则填 0。

在 `exercises/ch14/02_sampling.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch14/02_sampling.py
```

<!-- side -->

### 改参结果　negatives = 1

![总损失变为 0.254，恰好少了约 0.693。其他点积没有变。比较不同负例数时，要留意损失里累加了多少项。](../../reports/ch14/figures/14_2_compare.png)

### 接到 14.3

要批量学习，就得知道怎样选中心、怎样抽噪声，以及句子两端空出来的位置该怎么办。

运行图保存在 `artifacts/ch14/figures/14_2.png`。
