# 16.1 使用Jupyter Notebook

教材 PDF 第 759-765 页，正文第 741-747 页。[图解实验](../../reports/ch16/index.html#s1) · [程序](../../lessons/ch16/01_notebook.py) · [PDF](<../../output/pdf/16.1-使用Jupyter Notebook-实验手册.pdf>) · [可运行笔记本](../../lessons/ch16/01_notebook.ipynb) · [复现条件](../../reports/ch16/verification.md)

## 01 斜率改成 4，为什么最后一个数还是 6？

上一章训练了 BERT。假如你调了学习率，图却一模一样，先别急着评价模型。试一条能心算的直线。输入是 1、2、3，斜率为 2，输出是 2、4、6。现在把斜率改成 4，哪一步会把 6 变成 12？

Notebook 把说明、代码和输出放在同一个文件里。执行代码的是内核，也就是保存变量的 Python 进程。它按你实际运行的顺序工作。给斜率重新赋值，只会改变这个变量。之前算出的列表仍保留那三个数，除非再算一次。

### 把文件、内核和结果分开看

| 对象 | 它记住了什么 |
| --- | --- |
| Markdown 格 | 标题、解释、公式，运行后排版显示 |
| 代码格 | 保存代码，运行时交给内核执行 |
| 内核 | 当前变量和导入的库，重启后清空 |
| 保存过的输出 | 上次显示的结果，打开文件时可能仍可见 |

<!-- side -->

### 亲手把旧结果找出来

用 VS Code 打开 lessons/ch16/01_notebook.ipynb，选 openmmlab 内核。双击开头的说明，改一个词，按 Ctrl+Enter 运行当前格。接着用 Shift+Enter 运行并移到下一格。

看到 4 和 6 时停下。第一项是新斜率，第二项来自旧列表。再运行生成列表的格子，往下读数。最后选“重启内核并运行所有单元格”，检验从空白状态能否重现 4 和 12。

<!-- pagebreak -->

## 02 按执行顺序读三根柱子

![虚线是 4 × 3 的结果。中间的柱子仍在 6，直到右侧重算列表才碰到虚线。](../../reports/ch16/figures/16_1.png)

中间一列已经改了斜率，列表末项却仍是 6。重算后才变成 12。脚本会在新内核中执行笔记本副本，最后再测量 AB 和 A 转置乘 B 在 CPU 上各运行 8 次的中位耗时。

<!-- side -->

### 笔记本里的三次操作

```python
x = [1, 2, 3]
slope = 2
y = [slope * value for value in x]
slope = 4
print(slope, y[-1])
y = [slope * value for value in x]
print(slope, y[-1])
```

方括号里的 for 依次把 1、2、3 交给 value，每次乘当前斜率，把算好的数装进新列表。下标 -1 取列表末项。

第二次生成列表才用到 4。回到训练代码，改完学习率要让优化器实际采用新值，再重新训练和画图。只重画旧记录，曲线当然不变。

<!-- pagebreak -->

## 03 跳过重算，检查旧列表是否还在

打开 `lessons/ch16/01_notebook.py`，在项目根目录的 PowerShell 中执行前两行。看完图再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch16/01_notebook.py --guided
& $py lessons/ch16/01_notebook.py --refresh 0
```

默认执行 6 个代码格，读到 12。第三行跳过重算格，读到 6。可打开 artifacts/ch16/01_last_run.ipynb 查看最近一次的执行序号和输出。

### 随堂练习

先用斜率 3 算好列表，输入末项为 5。只把斜率改为 7，不重算列表，读取旧列表末项得到多少？

在 `exercises/ch16/01_notebook.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch16/01_notebook.py
```

<!-- side -->

### 改参结果　refresh = 0

![只运行 5 个代码格，末项仍为 6。斜率已经是 4，旧的计算结果却没有自动更新。](../../reports/ch16/figures/16_1_compare.png)

### 接到 16.2

在自己电脑上，浏览器和内核离得很近。如果内核在云端，关掉网页后，哪台机器还在运行、还会计费？

运行图保存在 `artifacts/ch16/figures/16_1.png`。
