# 16.2 使用Amazon SageMaker

教材 PDF 第 765-768 页，正文第 747-750 页。[图解实验](../../reports/ch16/index.html#s2) · [程序](../../lessons/ch16/02_sagemaker.py) · [PDF](<../../output/pdf/16.2-使用Amazon SageMaker-实验手册.pdf>) · [复现条件](../../reports/ch16/verification.md)

## 01 笔记本网页关了，云上的机器停了吗？

在本机跑通直线后，想换台有 GPU 的机器训练大模型。SageMaker AI 可以替你配置运行 Jupyter 的环境。这里沿用教材的经典 Notebook Instance。你的电脑显示网页，远端实例负责计算，磁盘保存文件。

三者的生命周期不同。训练结束时关掉网页，实例可能仍在运行。用 Stop 请求停机，确认状态变为 Stopped。保留下来的存储仍可能收费。单独启动的训练任务或推理端点也要分别检查。

### 从准备到收尾

| 阶段 | 在云上需要核对 |
| --- | --- |
| 开始前 | 开多因素认证，设预算提醒，核对区域和配额 |
| 创建 | 选合适的实例与磁盘，执行角色只给必要权限 |
| InService | 打开 Jupyter，选择内核，先跑一批数据 |
| 收尾 | 保存到持久存储，停止实例并确认最终状态 |

<!-- side -->

### 用一张假想账单算清楚

假设计算每小时 3.60 个单位。实际工作 30 分钟，关掉网页又过 60 分钟才停机。计算共用 1.5 小时，花 5.40。磁盘保留一天，每小时 0.01，再加 0.24，合计 5.64。

本节只做本地估算。真实费率请按区域、机型和服务查价。预算提醒可能有延迟，也不会自动替你停机。Studio 空间有自己的管理入口，先辨认资源类型。

<!-- pagebreak -->

## 02 看清关网页和停止实例之间的时间

![蓝色虚线处关掉网页，橙色区间里实例仍在运行。右图把计算和存储拆开。](../../reports/ch16/figures/16_2.png)

只改变空闲分钟数。多等一小时，计算费正好多出 3.60。磁盘一直保留 24 小时，因此两次存储费相同。没有连接 AWS，也没有产生账单。

<!-- side -->

### 02_sagemaker.py 的 estimate

```python
compute_minutes = 30 + idle
compute = 360 * compute_minutes // 60
storage = 24 * 1
total = (compute + storage) / 100
```

先把金额换成百分之一单位，每小时 360，每分钟 6。这里能整除，双斜线取整数商不会丢掉小数。最后除以 100 换回原单位。

若要更新教材代码，先保存自己的笔记，查看 git status 和 git diff。另开分支或在新目录核对新版，确认改动都保留下来，再重新运行。

<!-- pagebreak -->

## 03 将空闲时间从 60 分钟改成 0

打开 `lessons/ch16/02_sagemaker.py`，在项目根目录的 PowerShell 中执行前两行。看完图再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch16/02_sagemaker.py --guided
& $py lessons/ch16/02_sagemaker.py --idle 0
```

两次都工作半小时。看橙色区间消失后右侧哪一根柱子没有变化。还可试 --idle 15，先估算多出的费用。

### 随堂练习

按本例费率，工作结束后又空闲 45 分钟才停机。仅这段空闲增加多少个计费单位？

在 `exercises/ch16/02_sagemaker.py` 里替换 `None`，保存后执行下行核对。

```powershell
& $py exercises/ch16/02_sagemaker.py
```

<!-- side -->

### 改参结果　idle = 0

![工作结束就停机，计算费降到 1.80，磁盘仍占 0.24，合计 2.04 个假设计费单位。](../../reports/ch16/figures/16_2_compare.png)

### 接到 16.3

托管服务替你准备了环境。换成自己管理的 EC2 主机，还要考虑远程访问和中断后怎样接着训练。

运行图保存在 `artifacts/ch16/figures/16_2.png`。
