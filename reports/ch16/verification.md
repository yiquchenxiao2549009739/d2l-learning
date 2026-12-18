# 附录 · 从一条直线到一次可复现的训练

[离线读图页](index.html) · [配套笔记本](../../lessons/ch16/01_notebook.ipynb) · [附录代码](../../lessons/ch16) · [项目首页](../../README.md)

假如输入 3，输出本应是 12，却看到 6，你会先检查什么？先把内核清空，重跑生成结果的那一格。若换到另一台机器才出错，就比较两边的代码、优化器状态和第一次更新。这六节练的都是如何找到**最早出现差异的一步**。

## 本地复现

2026-12-18，Windows，使用已有 openmmlab 环境。Python 3.8.20、PyTorch 2.4.1+cu121、Matplotlib 3.7.2、d2l 0.17.6。Notebook 7.2.2、nbformat 5.10.4、nbclient 0.8.0、ipykernel 6.29.5。Git 2.56.1.windows.1。没有额外安装依赖。下表每行对应 `lessons/ch16/` 中的一个程序。练习在 `exercises/ch16/` 同名文件内。

| 小节 | 程序 | 默认值 | 对照值 | 运行记录 |
| --- | --- | --- | --- | --- |
| [16.1 使用Jupyter Notebook](../../docs/ch16/01_notebook.md) | `01_notebook.py` | `--refresh 1` | `--refresh 0` | [默认](16_1_metrics.json) · [改参](16_1_compare_metrics.json) |
| [16.2 使用Amazon SageMaker](../../docs/ch16/02_sagemaker.md) | `02_sagemaker.py` | `--idle 60` | `--idle 0` | [默认](16_2_metrics.json) · [改参](16_2_compare_metrics.json) |
| [16.3 使用Amazon EC2实例](../../docs/ch16/03_ec2.md) | `03_ec2.py` | `--optimizer 1` | `--optimizer 0` | [默认](16_3_metrics.json) · [改参](16_3_compare_metrics.json) |
| [16.4 选择服务器和GPU](../../docs/ch16/04_hardware.md) | `04_hardware.py` | `--batch 256` | `--batch 32` | [默认](16_4_metrics.json) · [改参](16_4_compare_metrics.json) |
| [16.5 为本书做贡献](../../docs/ch16/05_contribute.md) | `05_contribute.py` | `--stage 1` | `--stage 0` | [默认](16_5_metrics.json) · [改参](16_5_compare_metrics.json) |
| [16.6 d2l API 文档](../../docs/ch16/06_api.md) | `06_api.py` | `--mean 0` | `--mean 1` | [默认](16_6_metrics.json) · [改参](16_6_compare_metrics.json) |

在项目根目录打开 PowerShell。先运行默认值，再看对照。其他小节换掉文件名和参数即可。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch16/01_notebook.py --guided
& $py lessons/ch16/01_notebook.py --refresh 0
```

- 脚本每次输出图、JSON 和看图地址。交互终端会尝试打开本节页面，加 `--no-open` 可仅保存。普通运行只更新 `artifacts/ch16/` 中本节的上一次结果。
- 直接用浏览器打开本目录的 `index.html` 即可离线读图。默认与对照按钮会切换图片和滑块数据。“本次运行”展示新图，此时滑块明确使用默认存档。图可点击放大。
- 仅维护手册时使用 `--record` 重建相应的图和读数。之后运行 `& $py tools/build_ch16_reader.py` 更新离线页，核对文字和重新生成的 PDF。正式记录与对照记录各一份，计时会波动。
- 六节均可在本地完成。**没有登录云账号、申请实例、连接远程主机或向教材仓库提交修改**。下面有关云端的步骤供理解和查阅。操作真实云资源会产生费用。

## 16.1 · 一次干净的 Notebook 运行

1. 直接在 VS Code 打开 [01_notebook.ipynb](../../lessons/ch16/01_notebook.ipynb)，选 openmmlab 内核。也可在上述 PowerShell 中执行 `& $py -m notebook lessons/ch16/01_notebook.ipynb`，使用终端给出的本机地址，保管好登录令牌。
2. 双击 Markdown 格编辑说明。用 Ctrl+Enter 运行当前格，Shift+Enter 运行并前进。若不确定解释器，可在临时代码格执行 `import sys` 和 `print(sys.executable)`。
3. 第一次从头跑完。第 3 个代码格将斜率设成 4，仍打印 `4 6`。第 4 格重算列表，第 5 格打印 `4 12`。重启内核再运行，跳过重算格，读数是 `4 6`。最后重启并全部运行。
4. 脚本通过 nbclient 启动新内核，按代码格的 ID 选择是否重算。只把带输出的副本写入 `artifacts/ch16/01_last_run.ipynb`。手动启动过 Notebook 服务时，保存文件后回终端按 Ctrl+C 并按提示关闭。

教材计时题在最后一个代码格。CPU 三线程，两张 1024 × 1024 的矩阵，先预热和核对形状，再交替调整执行顺序。各 8 次的中位时间如下。

| 运行 | AB | A 转置乘 B |
| --- | --- | --- |
| 默认 | 6.6337 ms | 5.3967 ms |
| 跳过重算 | 6.0289 ms | 5.4652 ms |

这两次都是转置后的乘法耗时较短。内存布局、矩阵库和系统负载都会影响计时。前面那条直线与矩阵相互独立，不能把时间差归因于跳过一个格子。参考 [Jupyter Notebook 操作指南](https://jupyter-notebook.readthedocs.io/en/stable/notebook.html)。

## 16.2 · 经典 SageMaker AI Notebook Instance

本节沿用书里的 Notebook Instance。使用 Studio 空间、独立训练作业或部署端点时，资源的入口和停用方式会变化。先确认正在使用的产品。

1. **准备**　为账号启用多因素认证。先查区域、配额、实例与存储费率，设置预算提醒。预算提醒可能有延迟。给执行角色分配本例所需的最小权限，避免把访问密钥写入笔记本。
2. **运行**　如已有获准使用的实例，核对类型和存储。处于 InService 时打开 Jupyter，检查内核、包版本和设备。先运行 16.1 的小例子，再考虑扩大规模。
3. **保存与更新**　将要保留的文件放在实例的持久卷或已授权的持久存储，确认能读回。更新教材前检查 `git status` 和 `git diff`，备份笔记，在独立目录或分支比对新版本。停止实例会丢失未保存的内核变量。
4. **收尾**　发出 Stop 请求，检查实例最终为 Stopped。AWS 的 StopNotebookInstance 文档说明，请求停止时停止收取该实例计算费，保留存储卷。再核对保留卷、其他区域、独立训练任务和端点。关闭浏览器不会替你发出停止请求。

本地只演算假设费率。工作的 30 分钟加上 60 分钟空闲，计算费为 3.60 × 90 / 60 = 5.40。磁盘保留 24 小时，费用为 0.01 × 24 = 0.24。合计 5.64，立即停止则为 2.04。这里省略了网络等费用，不能据此估算实际账单。

参考 [Notebook 实例](https://docs.aws.amazon.com/sagemaker/latest/dg/nbi.html) · [停止语义](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StopNotebookInstance.html) · [更新实例](https://docs.aws.amazon.com/sagemaker/latest/dg/nbi-update.html) · [当前定价](https://aws.amazon.com/sagemaker/pricing/)。

## 16.3 · EC2、远程笔记本与断点续训

**怎样连接自己的远程环境**

先选区域、机型、镜像 AMI、磁盘和网络。镜像提供操作系统与预装软件。登录名随镜像变化。仅允许受信来源访问 SSH，私钥放在仓库外，首次连接先核对主机指纹。以下为已有授权主机的示意命令，用户名、域名与私钥路径都是占位示例。

```powershell
ssh -i "$HOME/.ssh/example.pem" -L 127.0.0.1:8899:127.0.0.1:8888 user@host.example
```

在远端已配置好的 Python 环境，先核对驱动、框架和真实设备运算，再按需启动服务。

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
python -c "import torch; print(torch.ones(1, device='cuda') + 1)"
python -m notebook --no-browser --ip=127.0.0.1 --port=8888 --port-retries=0
```

SSH 把本地 8899 端口转到远端只监听回环地址的 8888。保持 SSH 连接，在本机浏览器打开 `http://127.0.0.1:8899`，使用远端服务要求的身份验证。无需对公网开放 8888。驱动能识别卡、框架能用 CUDA、张量能实际运算是三项检查。CPU 主机可跳过 GPU 专用命令。结束时保存、停止服务、退出连接，另行检查实例状态。

**断开连接后靠什么恢复**

本地 CPU 使用 float64、无偏置直线、x 从 1 到 5、y = 4x、半平方误差的均值、学习率 0.025 和动量系数 0.8。每一步都使用全部五个样本。先算 4 步，把模型、优化器和步数保存到临时检查点。原进程连续算到第 12 步，[另一个进程](../../lessons/ch16/resume.py) 从检查点接着算。

第 4 步斜率 5.672923，动量 -48.689438。五个输入平方的平均值为 11，因此新梯度等于 11 × (5.672923 − 4) ≈ 18.402。下表解释为什么同一权重会往两个方向走。

| 第 5 步 | 更新时用的动量 | 新斜率 | 续训期间与连续训练的最大差 |
| --- | --- | --- | --- |
| 完整恢复 | 0.8 × (−48.689438) + 18.402 | 6.18666 | 0 |
| 只恢复权重 | 18.402 | 5.21287 | 1.48564 |

临时检查点用于进程间交接，实验后自动清理。真实任务要定期写入可恢复的持久存储并验证读回。Spot 容量可能被回收。使用 EBS 根卷的实例停止后，保留的卷仍可能收费。终止实例后能否保留每块 EBS 卷取决于它的 `DeleteOnTermination`。实例存储上的数据在停止或终止后会丢失。镜像可复用系统配置，训练进度另存。

参考 [AWS 对 EBS 和实例存储的说明](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/preserving-volumes-on-termination.html) · [Spot 中断](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html) · [PyTorch 保存训练检查点](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)。

## 16.4 · 在同一台电脑上，批量变大有什么影响

默认实验使用三线程 CPU 和 NVIDIA GeForce RTX 4060 Laptop GPU。网络为 1024 → 512 → ReLU → 1，共 525313 个参数。用固定起点、float32、同一组随机数据的不同长度前缀，目标为第一列乘 4。每步包括清梯度、前向、均方误差、反向和 SGD 更新。

| 每批条数 | CPU 条/秒 | GPU 条/秒 | GPU 毫秒/步 | 峰值张量显存 MiB |
| --- | --- | --- | --- | --- |
| 16 | 27562 | 22547 | 0.710 | 20.35 |
| 32 | 47420 | 44628 | 0.717 | 20.45 |
| 64 | 65471 | 92315 | 0.693 | 20.64 |
| 128 | 83105 | 177371 | 0.722 | 21.01 |
| 256 | 119411 | 340845 | 0.751 | 21.76 |
| 512 | 137963 | 774818 | 0.661 | 23.26 |

每档先预热 4 步，记录 7 组，每组 8 步。GPU 在每组前后同步。用 7 个组内平均耗时的中位数换算吞吐量。数据已在设备上，读盘、预处理和首次复制不在计时内。显存取 `torch.cuda.max_memory_allocated()`，不包括整个进程占用和驱动开销。

`--batch 32` 会重测六档，并将橙线移至 32。重测这一档为每秒 45085 条，与默认图中 44628 条的差异来自两次独立计时。系统负载、温度与电源管理可能造成更大波动。尽量在同一轮中比较不同批量。无 CUDA 时自动选择 CPU，也可用 `--cpu` 运行，右图会显示每步耗时。

实际选型时先让代表性模型跑通并留出显存余量，再加上真实数据管线计时。估算成本时，把达到目标验证效果所需的训练时间乘每小时成本。若用多卡，还要测同步通信、PCIe 带宽和扩展效率。这里没有测试多卡性能。

## 16.5 · 让别人能拿到这次改动

[05_contribute.py](../../lessons/ch16/05_contribute.py) 在项目忽略的目录内创建新的临时仓库，检查根目录与远端列表后建立初始提交，再切到 `fix-slope` 分支。每次读取三份 `rule.json` 并计算输入 3 的输出。它只使用临时仓库的演示身份，不更改全局 Git 配置。

| 操作 | 工作区 | 暂存区 | HEAD |
| --- | --- | --- | --- |
| 初始斜率 2 | 6 | 6 | 6 |
| 编辑为 4 | 12 | 6 | 6 |
| 暂存 | 12 | 12 | 6 |
| 检查并提交 | 12 | 12 | 12 |

改用 `--stage 0` 后，停在编辑后的状态。程序检查到暂存区无改动，新增提交数为 0。普通 `git commit` 使用暂存内容。即便已暂存，随后再编辑的部分仍留在工作区。

真要给教材改一处代码，先阅读目标仓库当前贡献指南，定位对应语言和框架的 Markdown 源文件。Fork 后克隆，在新分支修一处问题。检查框架标签，例如 `#@tab pytorch`，用新内核重跑并按项目要求清理输出。用 `git diff` 看改动，按文件暂存，再用 `git diff --cached` 检查即将提交的内容。推送到自己的分支后，向上游提一个便于审阅的 Pull Request，说明复现步骤、预期和测试结果，再看持续集成（CI）的检查和评审意见。

参考 [Git 记录每次更新](https://git-scm.com/book/zh/v2/Git-基础-记录每次更新到仓库) · [从 Fork 创建 Pull Request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request-from-a-fork) · [教材源码仓库](https://github.com/d2l-ai/d2l-en)。

## 16.6 · 查本机 API，再用一批数据核对

在 16.1 的笔记本新建代码格。用 `signature` 看调用时要交给函数哪些信息，用 `getsource` 看真正的计算。在线最新版和书里的版本可能不同。

```python
import inspect
from importlib.metadata import version
from d2l import torch as d2l

print(version("d2l"))
print(inspect.signature(d2l.sgd))
print(inspect.getsource(d2l.sgd))
```

| 分类 | 本机 0.17.6 的调用入口 | 核对重点 |
| --- | --- | --- |
| 模型 | `linreg(X, w, b)` | 输入矩阵乘权重再加偏置，本例偏置为 0 |
| 模型 | `BERTModel` | [完整参数列表](16_6_metrics.json)里有词表大小、隐藏维度、注意力头数和层数 |
| 数据 | `load_array(data_arrays, batch_size, is_train=True)` | 本例指定 is_train=False，保持样本次序 |
| 训练 | `squared_loss(y_hat, y)` | 返回逐项半平方误差 |
| 训练 | `sgd(params, lr, batch_size)` | 除以批量大小，更新并清零梯度 |
| 公用 | `try_gpu(i=0)`、`Timer()` | 查选用的设备，分段计时 |

x = 1 到 5，y = 4x，起点为零，学习率 0.04。每轮按 3 条、2 条分成两批，四轮共八步。对第一批，梯度和为 −4 − 16 − 36 = −56。若只在更新时平均，斜率变成 0 − 0.04 × (−56) / 3 ≈ 0.7467。

| 方式 | 第一步 | 第二步 | 第八步 | 与 PyTorch 参照的最大绝对差 |
| --- | --- | --- | --- | --- |
| 半平方损失求和，交给 d2l.sgd | 0.7467 | 3.4144 | 3.9982 | 1.11e-16 |
| 半平方损失取均值，仍交给 d2l.sgd | 0.2489 | 1.7868 | 3.6251 | 1.62756 |

PyTorch 参照对半平方损失取均值，随后执行 `torch.optim.SGD.step()`，每批反传前手动清梯度。比较两个实现时，先对齐损失中的 1/2、实际批量、学习率和样本顺序。若尾批只有两条，分母取 `len(X)`，沿用固定值 3 会让第二步就产生偏差。

回到 [3.2 从零开始](../../lessons/ch03/02_linear_regression_scratch.py) 和 [3.3 简洁实现](../../lessons/ch03/03_linear_regression_concise.py)，在两份代码里分别找出梯度平均的位置。这也给读更大的模型提供了一种检查方法。
