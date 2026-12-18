# 16.5 为本书做贡献

教材 PDF 第 781-785 页，正文第 763-767 页。[图解实验](../../reports/ch16/index.html#s5) · [程序](../../lessons/ch16/05_contribute.py) · [PDF](<../../output/pdf/16.5-为本书做贡献-实验手册.pdf>) · [复现条件](../../reports/ch16/verification.md)

## 01 自己跑对了，为什么别人拿到的还是旧结果？

前面把 y = 4x 的结果测清楚了。假设教材的一处示例仍把斜率写成 2。你改成 4，输入 3，电脑上已经显示 12。另一位同学取到你分享的提交，读到的却还是 6。改动停在哪一步了？

Git 里有三份值得比较的内容。编辑器写入工作区，git add 把当时的文件内容放入暂存区，普通的 git commit 再把暂存快照记进历史。暂存之后又编辑，后改的部分还得重新检查和暂存。

### 沿着同一个文件找差异

| 要比较的版本 | 对应命令 |
| --- | --- |
| 查看哪些文件有变化 | git status --short |
| 工作区和暂存区 | git diff -- rule.json |
| 暂存区和最新提交 | git diff --cached -- rule.json |
| 直接读最新提交 | git show HEAD:rule.json |

<!-- side -->

### 给教材提一处容易核查的修改

小笔误可以找到对应的 Markdown 源文件，在线编辑并预览。代码修改先 Fork 到自己的账号，克隆后从新分支开始。保留框架标记，例如 PyTorch 代码格的 #@tab pytorch。用干净内核重跑相关例子。

核对差异，按项目约定清理输出，提交后推送到自己的分支。再向原项目发 Pull Request，说明原来的问题、改动和验证方法。等自动测试和维护者评审，一次聚焦一个问题。

<!-- pagebreak -->

## 02 沿列看操作，沿行看版本

![每个格子都读取对应版本里的斜率，乘以同一个输入 3。绿色代表结果已改成 12。](../../reports/ch16/figures/16_5.png)

从第二列到第四列，12 先出现在工作区，再到暂存区，最后才进入最新提交。脚本创建独立的临时 Git 仓库并实际提交，没有远端，也不会向教材项目提请求。

<!-- side -->

### 05_contribute.py 的 Git 操作

```python
write(4)
if stage:
    git("add", "--", "rule.json")
staged = git("diff", "--cached",
             "--name-only").splitlines()
git("diff", "--cached", "--check")
```

write(4) 只改工作文件。git 是本例封装的函数，会在临时目录执行命令。两个短横线把选项和文件名分开。splitlines 把输出拆成文件名列表。

最后一行查空白等格式问题。它不会判断数学是否正确，程序还会读取暂存版本，确认输入 3 时能得到 12，再决定是否提交。

<!-- pagebreak -->

## 03 跳过暂存，看哪一行保留旧值

打开 `lessons/ch16/05_contribute.py`，在项目根目录的 PowerShell 中执行前两行。看完图再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch16/05_contribute.py --guided
& $py lessons/ch16/05_contribute.py --stage 0
```

默认在临时分支多出一个提交。第三行跳过 git add，检查时发现暂存区没有新内容，所以程序不会创建空提交。两次实验结束后临时目录自动清理。

### 随堂练习

先把斜率 4 暂存，再把工作区斜率改成 7。没有再次暂存就执行普通 git commit。新提交对输入 5 的预测是多少？

在 `exercises/ch16/05_contribute.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch16/05_contribute.py
```

<!-- side -->

### 改参结果　stage = 0

![工作区已经读到 12，暂存和最新提交仍是 6。此时直接分享旧提交，别人看不到这次修正。](../../reports/ch16/figures/16_5_compare.png)

### 接到 16.6

同一份代码到了另一台机器上，库版本和函数用法也可能影响结果。最后一节用一个真实更新步骤检查 d2l 的行为。

运行图保存在 `artifacts/ch16/figures/16_5.png`。
