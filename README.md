# 李沐《动手学深度学习》学习项目

从“看懂简单代码”开始，逐步做到自己实现、训练和解释模型。

## 附录 · 深度学习工具（16.1–16.6）

**[打开六节离线看图页](reports/ch16/index.html)**　先想一个问题。把直线的斜率从 2 改为 4，同样输入 3，结果怎么还是 6？从这条直线出发，逐步检查笔记本的执行顺序、远端机器的状态、训练断点、硬件速度、Git 提交和工具函数。

本地用浏览器打开 `reports/ch16/index.html`，可以拖动滑块，逐步检查同一次实验。点“对照”查看改变一个条件后的结果。第 16.6 节底部有六种常见问题和对应的检查方法。GitHub 上可直接点节名、PDF 或[配套笔记本](lessons/ch16/01_notebook.ipynb)。

| 节次 | 这一节解决的问题 | 动手 |
| --- | --- | --- |
| [16.1 使用Jupyter Notebook](docs/ch16/01_notebook.md) | 斜率改成 4，为什么最后一个数还是 6？ | [PDF](output/pdf/16.1-使用Jupyter%20Notebook-实验手册.pdf) · [程序](lessons/ch16/01_notebook.py) · [练习](exercises/ch16/01_notebook.py) |
| [16.2 使用Amazon SageMaker](docs/ch16/02_sagemaker.md) | 笔记本网页关了，云上的机器停了吗？ | [PDF](output/pdf/16.2-使用Amazon%20SageMaker-实验手册.pdf) · [程序](lessons/ch16/02_sagemaker.py) · [练习](exercises/ch16/02_sagemaker.py) |
| [16.3 使用Amazon EC2实例](docs/ch16/03_ec2.md) | 训练到第 4 步断了，只带走权重够吗？ | [PDF](output/pdf/16.3-使用Amazon%20EC2实例-实验手册.pdf) · [程序](lessons/ch16/03_ec2.py) · [练习](exercises/ch16/03_ec2.py) |
| [16.4 选择服务器和GPU](docs/ch16/04_hardware.md) | 每一步用时更长，每秒怎么还处理得更多？ | [PDF](output/pdf/16.4-选择服务器和GPU-实验手册.pdf) · [程序](lessons/ch16/04_hardware.py) · [练习](exercises/ch16/04_hardware.py) |
| [16.5 为本书做贡献](docs/ch16/05_contribute.md) | 自己跑对了，为什么别人拿到的还是旧结果？ | [PDF](output/pdf/16.5-为本书做贡献-实验手册.pdf) · [程序](lessons/ch16/05_contribute.py) · [练习](exercises/ch16/05_contribute.py) |
| [16.6 d2l API 文档](docs/ch16/06_api.md) | 已经取过平均，为什么斜率只走了三分之一？ | [PDF](output/pdf/16.6-d2l%20API%20文档-实验手册.pdf) · [程序](lessons/ch16/06_api.py) · [练习](exercises/ch16/06_api.py) |

在 VS Code 选择 openmmlab，运行“16.1 使用Jupyter Notebook · 看图演示”。想自己控制执行顺序，可以打开 [01_notebook.ipynb](lessons/ch16/01_notebook.ipynb)，选同一个内核后用 Shift+Enter 逐格运行。也可在项目根目录的 PowerShell 里运行下面三行，先看默认图，再跳过重算。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch16/01_notebook.py --guided
& $py lessons/ch16/01_notebook.py --refresh 0
```

普通运行把本节最新的图和数据放在 `artifacts/ch16/`。六个程序均可离线运行。16.2 使用假设计费单位，16.3 用本机新进程验证续训，16.4 由本机 CPU 和 GPU 实测，16.5 在独立临时仓库演示。详见[复现步骤、读数和官方资料](reports/ch16/verification.md)。

第 2–15 章正文 114 节和附录 6 节的教学材料已齐，共 **120/120 节**。第 1 章引言单列。练习反馈和个人掌握情况另见[学习进度](progress.md)。

## 第 15 章 · 自然语言处理：应用

**[打开本地看图页](reports/ch15/index.html)**，从一句先批评、后赞扬的影评开始。读到 slow 就截断，模型还有机会看到后面那句 but the ending was wonderful 吗？前三节围绕这个问题比较文本预处理、双向 LSTM 和 textCNN。后四节把一句话换成两句，从人工判断走到注意力和 BERT 微调。

本地用浏览器打开 `reports/ch15/index.html` 就能拖动滑块、展开手算例子、切换实测对照图。15.3 和 15.7 的页面底部可以把同一道题交给不同模型，对照它们的预测。GitHub 上可直接点下表的节名或 PDF。

| 节次 | 这一节解决的问题 | 动手 |
| --- | --- | --- |
| [15.1 情感分析及数据集](docs/ch15/01_imdb.md) | 影评只读前半段，会不会把差评看成好评？ | [PDF](output/pdf/15.1-情感分析及数据集-实验手册.pdf) · [程序](lessons/ch15/01_imdb.py) · [练习](exercises/ch15/01_imdb.py) |
| [15.2 情感分析：使用循环神经网络](docs/ch15/02_bilstm.md) | 从左往右读完，再从右往左读，最后用哪两个向量？ | [PDF](output/pdf/15.2-情感分析：使用循环神经网络-实验手册.pdf) · [程序](lessons/ch15/02_bilstm.py) · [练习](exercises/ch15/02_bilstm.py) |
| [15.3 情感分析：使用卷积神经网络](docs/ch15/03_textcnn.md) | 一段短语出现在句首还是句尾，卷积怎样把它找出来？ | [PDF](output/pdf/15.3-情感分析：使用卷积神经网络-实验手册.pdf) · [程序](lessons/ch15/03_textcnn.py) · [练习](exercises/ch15/03_textcnn.py) |
| [15.4 自然语言推断与数据集](docs/ch15/04_snli.md) | 知道一个孩子正在跑，能推出他在去学校吗？ | [PDF](output/pdf/15.4-自然语言推断与数据集-实验手册.pdf) · [程序](lessons/ch15/04_snli.py) · [练习](exercises/ch15/04_snli.py) |
| [15.5 自然语言推断：使用注意力](docs/ch15/05_attention.md) | 假设里多了 school，前提中有哪个词能支持它？ | [PDF](output/pdf/15.5-自然语言推断：使用注意力-实验手册.pdf) · [程序](lessons/ch15/05_attention.py) · [练习](exercises/ch15/05_attention.py) |
| [15.6 针对序列级和词元级应用微调BERT](docs/ch15/06_heads.md) | 同一个 BERT，怎样既能评影评，又能圈出答案？ | [PDF](output/pdf/15.6-针对序列级和词元级应用微调BERT-实验手册.pdf) · [程序](lessons/ch15/06_heads.py) · [练习](exercises/ch15/06_heads.py) |
| [15.7 自然语言推断：微调BERT](docs/ch15/07_finetune.md) | 只训练最后一层，和让 BERT 一起学，差别在哪里？ | [PDF](output/pdf/15.7-自然语言推断：微调BERT-实验手册.pdf) · [程序](lessons/ch15/07_finetune.py) · [练习](exercises/ch15/07_finetune.py) |

本机已准备好数据。VS Code 选择 openmmlab，按 F5 运行“15.1 情感分析及数据集 · 看图演示”。也可以在项目根目录打开 PowerShell，先执行前两行，再用第三行把长度上限减半。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch15/01_imdb.py --guided
& $py lessons/ch15/01_imdb.py --length 64
```

普通运行把图和指标放在 `artifacts/ch15/`。交互终端会尝试打开本次结果，加 `--no-open` 只保存文件。新机器请先看[数据准备、运行条件与实测结果](reports/ch15/verification.md)。本章使用 IMDb、SNLI 的教学子集和教材发布的 bert.small。

第 15 章结束后，可接着看[附录 16.1](docs/ch16/01_notebook.md)，从干净的内核重新执行一次笔记本。

## 第 14 章 · 自然语言处理：预训练

**[用浏览器打开整章看图页](reports/ch14/index.html)**。从 `cats like milk` 开始。把中间的 like 给模型，它可以学着猜两侧的词。把两侧给模型，它又可以学着猜中间。到第 14.8 节，再把 bank 放进两句不同的话，看看邻居怎样改变这个词的表示。

下载项目后，本地打开 `reports/ch14/index.html` 即可看图、拖动滑块、展开手算例子。试试在 14.3 移动中心词，在 14.6 逐步合并字符，在 14.10 对比两个预训练任务。GitHub 在线阅读可以直接点节名或 PDF。

| 节次 | 这一节解决的问题 | 动手 |
| --- | --- | --- |
| [14.1 词嵌入（word2vec）](docs/ch14/01_word2vec.md) | 只给一句 cats like milk，训练的答案从哪来？ | [PDF](output/pdf/14.1-词嵌入（word2vec）-实验手册.pdf) · [程序](lessons/ch14/01_word2vec.py) · [练习](exercises/ch14/01_word2vec.py) |
| [14.2 近似训练](docs/ch14/02_sampling.md) | 词表有四十万行，能只算几个分数吗？ | [PDF](output/pdf/14.2-近似训练-实验手册.pdf) · [程序](lessons/ch14/02_sampling.py) · [练习](exercises/ch14/02_sampling.py) |
| [14.3 用于预训练词嵌入的数据集](docs/ch14/03_ptb.md) | 为什么句子两端要留空，中间却放得满？ | [PDF](output/pdf/14.3-用于预训练词嵌入的数据集-实验手册.pdf) · [程序](lessons/ch14/03_ptb.py) · [练习](exercises/ch14/03_ptb.py) |
| [14.4 预训练word2vec](docs/ch14/04_skipgram.md) | 训练损失一直降，词向量就一直在变好吗？ | [PDF](output/pdf/14.4-预训练word2vec-实验手册.pdf) · [程序](lessons/ch14/04_skipgram.py) · [练习](exercises/ch14/04_skipgram.py) |
| [14.5 全局向量的词嵌入（GloVe）](docs/ch14/05_glove.md) | 为什么 water 很常见，却不容易区分冰和蒸汽？ | [PDF](output/pdf/14.5-全局向量的词嵌入（GloVe）-实验手册.pdf) · [程序](lessons/ch14/05_glove.py) · [练习](exercises/ch14/05_glove.py) |
| [14.6 子词嵌入](docs/ch14/06_subword.md) | 没见过 replaying，为什么还能利用 play？ | [PDF](output/pdf/14.6-子词嵌入-实验手册.pdf) · [程序](lessons/ch14/06_subword.py) · [练习](exercises/ch14/06_subword.py) |
| [14.7 词的相似性和类比任务](docs/ch14/07_analogy.md) | 与意大利最像的词，为什么不是它的首都？ | [PDF](output/pdf/14.7-词的相似性和类比任务-实验手册.pdf) · [程序](lessons/ch14/07_analogy.py) · [练习](exercises/ch14/07_analogy.py) |
| [14.8 来自Transformers的双向编码器表示（BERT）](docs/ch14/08_bert.md) | 同一个 bank，怎样从前后文读出不同的意思？ | [PDF](output/pdf/14.8-来自Transformers的双向编码器表示（BERT）-实验手册.pdf) · [程序](lessons/ch14/08_bert.py) · [练习](exercises/ch14/08_bert.py) |
| [14.9 用于预训练BERT的数据集](docs/ch14/09_wiki.md) | 图上只有两个 [MASK]，为什么可能要预测三个词？ | [PDF](output/pdf/14.9-用于预训练BERT的数据集-实验手册.pdf) · [程序](lessons/ch14/09_wiki.py) · [练习](exercises/ch14/09_wiki.py) |
| [14.10 预训练BERT](docs/ch14/10_pretrain.md) | 遮词预测变好了，就能判断两句话是否相邻吗？ | [PDF](output/pdf/14.10-预训练BERT-实验手册.pdf) · [程序](lessons/ch14/10_pretrain.py) · [练习](exercises/ch14/10_pretrain.py) |

在本机 VS Code 选择 openmmlab，运行“14.1 词嵌入（word2vec） · 看图演示”。也可以在项目根目录打开 PowerShell，执行前两行，看清箭头方向，再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch14/01_word2vec.py --guided
& $py lessons/ch14/01_word2vec.py --cbow 1
```

交互终端会尝试打开本次图。普通运行只更新 `artifacts/ch14/`。14.1、14.2、14.5、14.6、14.8 可直接用小例子运行。其余小节要用 PTB、GloVe 或 WikiText-2，换机器时请看[复现步骤和实测结果](reports/ch14/verification.md)。下一节为 15.1 情感分析及数据集。

## 第 13 章 · 计算机视觉

**先打开[本地看图页](reports/ch13/index.html)**，选 13.1，把裁剪比例从 70% 切到 45%。两张图同样大，猫身边的背景却越来越少。能否继续用“猫”这个标签？带着这个问题，先学分类，再给猫和狗画框、给行人涂色，最后用两份小型比赛数据练习输出预测。

下载项目后，用浏览器打开 `reports/ch13/index.html` 就可以离线切换 14 节的默认图和改参图，点图可放大。在线阅读可直接点下表的节名或 PDF。每节三页，依次讲原理、读代码和图、动手改一个条件。

| 节次 | 这一节解决的问题 | 动手 |
| --- | --- | --- |
| [13.1 图像增广](docs/ch13/01_augment.md) | 图放大回原尺寸，信息也回来了吗？ | [PDF](output/pdf/13.1-图像增广-实验手册.pdf) · [程序](lessons/ch13/01_augment.py) · [练习](exercises/ch13/01_augment.py) |
| [13.2 微调](docs/ch13/02_finetune.md) | 几百张照片，为什么可以只训练网络的一部分？ | [PDF](output/pdf/13.2-微调-实验手册.pdf) · [程序](lessons/ch13/02_finetune.py) · [练习](exercises/ch13/02_finetune.py) |
| [13.3 目标检测和边界框](docs/ch13/03_boxes.md) | 把狗翻到右边，边界框该怎么跟过去？ | [PDF](output/pdf/13.3-目标检测和边界框-实验手册.pdf) · [程序](lessons/ch13/03_boxes.py) · [练习](exercises/ch13/03_boxes.py) |
| [13.4 锚框](docs/ch13/04_anchors.md) | 同一只狗被框了两次，该留哪一个？ | [PDF](output/pdf/13.4-锚框-实验手册.pdf) · [程序](lessons/ch13/04_anchors.py) · [练习](exercises/ch13/04_anchors.py) |
| [13.5 多尺度目标检测](docs/ch13/05_scales.md) | 为什么小物体更怕候选中心偏一点？ | [PDF](output/pdf/13.5-多尺度目标检测-实验手册.pdf) · [程序](lessons/ch13/05_scales.py) · [练习](exercises/ch13/05_scales.py) |
| [13.6 目标检测数据集](docs/ch13/06_bananas.md) | 一行 CSV，怎么变成图上准确的香蕉框？ | [PDF](output/pdf/13.6-目标检测数据集-实验手册.pdf) · [程序](lessons/ch13/06_bananas.py) · [练习](exercises/ch13/06_bananas.py) |
| [13.7 单发多框检测（SSD）](docs/ch13/07_ssd.md) | 怎样一次前向就给出目标分数和位置？ | [PDF](output/pdf/13.7-单发多框检测（SSD）-实验手册.pdf) · [程序](lessons/ch13/07_ssd.py) · [练习](exercises/ch13/07_ssd.py) |
| [13.8 区域卷积神经网络（R-CNN）系列](docs/ch13/08_rcnn.md) | 先挑出一块区域，能比画矩形多知道什么？ | [PDF](output/pdf/13.8-区域卷积神经网络（R-CNN）系列-实验手册.pdf) · [程序](lessons/ch13/08_rcnn.py) · [练习](exercises/ch13/08_rcnn.py) |
| [13.9 语义分割和数据集](docs/ch13/09_masks.md) | 有两位行人时，前景应该有几种编号？ | [PDF](output/pdf/13.9-语义分割和数据集-实验手册.pdf) · [程序](lessons/ch13/09_masks.py) · [练习](exercises/ch13/09_masks.py) |
| [13.10 转置卷积](docs/ch13/10_transpose.md) | 四个数怎样铺成九个数？ | [PDF](output/pdf/13.10-转置卷积-实验手册.pdf) · [程序](lessons/ch13/10_transpose.py) · [练习](exercises/ch13/10_transpose.py) |
| [13.11 全卷积网络](docs/ch13/11_fcn.md) | 把图像分类器改成逐像素分类器，要动哪里？ | [PDF](output/pdf/13.11-全卷积网络-实验手册.pdf) · [程序](lessons/ch13/11_fcn.py) · [练习](exercises/ch13/11_fcn.py) |
| [13.12 风格迁移](docs/ch13/12_style.md) | 网络参数完全不变，怎么把山景变成秋色？ | [PDF](output/pdf/13.12-风格迁移-实验手册.pdf) · [程序](lessons/ch13/12_style.py) · [练习](exercises/ch13/12_style.py) |
| [13.13 实战Kaggle比赛：图像分类（CIFAR-10）](docs/ch13/13_cifar.md) | 一组图片怎样走到一份预测 CSV？ | [PDF](output/pdf/13.13-实战Kaggle比赛：图像分类（CIFAR-10）-实验手册.pdf) · [程序](lessons/ch13/13_cifar.py) · [练习](exercises/ch13/13_cifar.py) |
| [13.14 实战Kaggle比赛：狗的品种识别（ImageNet Dogs）](docs/ch13/14_dogs.md) | 第一名没变，为什么交叉熵会变？ | [PDF](output/pdf/13.14-实战Kaggle比赛：狗的品种识别（ImageNet%20Dogs）-实验手册.pdf) · [程序](lessons/ch13/14_dogs.py) · [练习](exercises/ch13/14_dogs.py) |

在本机 VS Code 选择 openmmlab，按 F5 运行“13.1 图像增广 · 看图演示”。也可以在项目根目录的 PowerShell 里运行前两行，观察左下角的猫，再执行第三行。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch13/01_augment.py --guided
& $py lessons/ch13/01_augment.py --crop 45
```

交互终端会尝试打开本次运行图。普通运行只更新 `artifacts/ch13/`，加 `--no-open` 可以只存图。新机器请先看[数据、权重与实测结果](reports/ch13/verification.md)，也可以从无需外部数据的 [13.10 转置卷积](docs/ch13/10_transpose.md) 开始。两份 Kaggle 练习只在本地生成演示 CSV。下一节是 14.1 词嵌入（word2vec）。

## 第 12 章 · 计算性能

第 12 章 **计算性能** 以四条样本串起七节课。先验证计算结果，再测时间、找出等待，最后把任务分给两个进程，检查训练目标有没有变。

**从[看图页](reports/ch12/index.html)开始。** 在本机用浏览器打开 `reports/ch12/index.html`，可以拖动滑块、对照关键代码、逐节切换，无需联网。GitHub 上直接点下表的讲义或 PDF 即可阅读。

| 节次 | 这一节解决的问题 | 动手 |
| --- | --- | --- |
| [12.1 编译器和解释器](docs/ch12/01_graph.md) | 怎样验证计算图和直接执行算的是同一个损失？ | [PDF](output/pdf/12.1-编译器和解释器-实验手册.pdf) · [程序](lessons/ch12/01_graph.py) · [练习](exercises/ch12/01_graph.py) |
| [12.2 异步计算](docs/ch12/02_async.md) | 为什么函数返回了，GPU 还在工作？ | [PDF](output/pdf/12.2-异步计算-实验手册.pdf) · [程序](lessons/ch12/02_async.py) · [练习](exercises/ch12/02_async.py) |
| [12.3 自动并行](docs/ch12/03_parallel.md) | 先准备下一批，再等待，能省下多少时间？ | [PDF](output/pdf/12.3-自动并行-实验手册.pdf) · [程序](lessons/ch12/03_parallel.py) · [练习](exercises/ch12/03_parallel.py) |
| [12.4 硬件](docs/ch12/04_hardware.md) | 为什么把多条样本合起来算能减少开销？ | [PDF](output/pdf/12.4-硬件-实验手册.pdf) · [程序](lessons/ch12/04_hardware.py) · [练习](exercises/ch12/04_hardware.py) |
| [12.5 多GPU训练](docs/ch12/05_split.md) | 为什么按组平均会让最后一条样本占一半？ | [PDF](output/pdf/12.5-多GPU训练-实验手册.pdf) · [程序](lessons/ch12/05_split.py) · [练习](exercises/ch12/05_split.py) |
| [12.6 多GPU的简洁实现](docs/ch12/06_ddp.md) | 为什么两个进程参数一致，结果仍然偏了？ | [PDF](output/pdf/12.6-多GPU的简洁实现-实验手册.pdf) · [程序](lessons/ch12/06_ddp.py) · [练习](exercises/ch12/06_ddp.py) |
| [12.7 参数服务器](docs/ch12/07_server.md) | 梯度和算出来后，为什么还要再传几轮？ | [PDF](output/pdf/12.7-参数服务器-实验手册.pdf) · [程序](lessons/ch12/07_server.py) · [练习](exercises/ch12/07_server.py) |

在 VS Code 选择 openmmlab，按 F5 运行本节“看图演示”。也可以在项目根目录的 PowerShell 中运行第一节，再改最后一条样本。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch12/01_graph.py --guided
& $py lessons/ch12/01_graph.py --last 9
```

每次在交互终端运行都会尝试打开本节的图，选择“看讲义图”可对照默认实验。加 `--no-open` 只保存图片和数据到 `artifacts/ch12/`。每节只有一道随堂题，练习文件里保留一处 `None`。[查看实验条件与结果](reports/ch12/verification.md)。下一节为 13.1 图像增广。

## 阅读版 PDF

| 小节 | 页数 | 文件 |
| --- | --- | --- |
| 2.1 数据操作 | 8 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/2.1-数据操作-学习讲义.pdf) |
| 2.2 数据预处理 | 7 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/2.2-数据预处理-学习讲义.pdf) |
| 2.3 线性代数 | 13 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/2.3-线性代数-学习讲义.pdf) |
| 2.4 微积分 | 13 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/2.4-微积分-学习讲义.pdf) |
| 2.5 自动微分 | 13 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/2.5-自动微分-学习讲义.pdf) |
| 2.6 概率 | 15 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/2.6-概率-学习讲义.pdf) |
| 2.7 查阅文档 | 6 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/2.7-查阅文档-学习讲义.pdf) |
| 3.1 线性回归 | 14 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/3.1-线性回归-学习讲义.pdf) |
| 3.2 从零实现线性回归 | 11 页 | [GitHub 存档](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/3.2-线性回归的从零开始实现-学习讲义.pdf) |
| 3.3 简洁实现线性回归 | 11 页 | [GitHub 存档](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/3.3-线性回归的简洁实现-学习讲义.pdf) |
| 3.4 softmax 回归 | 15 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/3.4-softmax回归-学习讲义.pdf) |
| 3.5 图像分类数据集 | 11 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/3.5-图像分类数据集-学习讲义.pdf) |
| 3.6 softmax 从零实现 | 15 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/3.6-softmax回归的从零开始实现-学习讲义.pdf) |
| 3.7 softmax 简洁实现 | 12 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/3.7-softmax回归的简洁实现-学习讲义.pdf) |
| 4.1 多层感知机 | 14 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.1-多层感知机-学习讲义.pdf) |
| 4.2 MLP从零实现 | 13 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.2-多层感知机的从零开始实现-学习讲义.pdf) |
| 4.3 MLP简洁实现 | 11 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.3-多层感知机的简洁实现-学习讲义.pdf) |
| 4.4 模型选择、欠拟合和过拟合 | 14 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.4-模型选择、欠拟合和过拟合-学习讲义.pdf) |
| 4.5 权重衰减 | 15 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.5-权重衰减-学习讲义.pdf) |
| 4.6 暂退法（Dropout） | 15 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.6-暂退法（Dropout）-学习讲义.pdf) |
| 4.7 前向传播、反向传播和计算图 | 16 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.7-前向传播、反向传播和计算图-学习讲义.pdf) |
| 4.8 数值稳定性和模型初始化 | 16 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.8-数值稳定性和模型初始化-学习讲义.pdf) |
| 4.9 环境和分布偏移 | 18 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.9-环境和分布偏移-学习讲义.pdf) |
| 4.10 实战Kaggle比赛：预测房价 | 19 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/4.10-实战Kaggle比赛：预测房价-学习讲义.pdf) |
| 5.1 层和块 | 14 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/5.1-层和块-学习讲义.pdf) |
| 5.2 参数管理 | 14 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/5.2-参数管理-学习讲义.pdf) |
| 5.3 延后初始化 | 10 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/5.3-延后初始化-学习讲义.pdf) |
| 5.4 自定义层 | 9 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/5.4-自定义层-学习讲义.pdf) |
| 5.5 读写文件 | 8 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/5.5-读写文件-学习讲义.pdf) |
| 5.6 GPU | 7 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/5.6-GPU-学习讲义.pdf) |
| 6.1 从全连接层到卷积 | 10 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/6.1-从全连接层到卷积-学习讲义.pdf) |
| 6.2 图像卷积 | 11 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/6.2-图像卷积-实验手册.pdf) |
| 6.3 填充和步幅 | 12 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/6.3-填充和步幅-实验手册.pdf) |
| 6.4 多输入多输出通道 | 12 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/6.4-多输入多输出通道-实验手册.pdf) |
| 6.5 汇聚层 | 12 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/6.5-汇聚层-实验手册.pdf) |
| 6.6 卷积神经网络（LeNet） | 20 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/6.6-卷积神经网络（LeNet）-实验手册.pdf) |
| 7.1 深度卷积神经网络（AlexNet） | 22 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/7.1-深度卷积神经网络（AlexNet）-实验手册.pdf) |
| 7.2 使用块的网络（VGG） | 22 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/7.2-使用块的网络（VGG）-实验手册.pdf) |
| 7.3 网络中的网络（NiN） | 22 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/7.3-网络中的网络（NiN）-实验手册.pdf) |
| 7.4 含并行连结的网络（GoogLeNet） | 25 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/7.4-含并行连结的网络（GoogLeNet）-实验手册.pdf) |
| 7.5 批量规范化 | 30 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/7.5-批量规范化-实验手册.pdf) |
| 7.6 残差网络（ResNet） | 27 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/7.6-残差网络（ResNet）-实验手册.pdf) |
| 7.7 稠密连接网络（DenseNet） | 24 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/7.7-稠密连接网络（DenseNet）-实验手册.pdf) |
| 8.1 序列模型 | 23 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/8.1-序列模型-实验手册.pdf) |
| 8.2 文本预处理 | 19 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/8.2-文本预处理-实验手册.pdf) |
| 8.3 语言模型和数据集 | 22 页 | [GitHub 存档 PDF](https://github.com/yiquchenxiao2549009739/d2l-learning/blob/main/output/pdf/8.3-语言模型和数据集-实验手册.pdf) |
| 8.4 循环神经网络 | 18 页 | [横向实验手册 PDF](output/pdf/8.4-循环神经网络-实验手册.pdf) |
| 8.5 循环神经网络的从零开始实现 | 22 页 | [横向实验手册 PDF](output/pdf/8.5-循环神经网络的从零开始实现-实验手册.pdf) |
| 8.6 循环神经网络的简洁实现 | 19 页 | [横向实验手册 PDF](output/pdf/8.6-循环神经网络的简洁实现-实验手册.pdf) |
| 8.7 通过时间反向传播 | 20 页 | [横向实验手册 PDF](output/pdf/8.7-通过时间反向传播-实验手册.pdf) |
| 9.1 门控循环单元（GRU） | 12 页 | [横向实验手册 PDF](output/pdf/9.1-门控循环单元（GRU）-实验手册.pdf) |
| 9.2 长短期记忆网络（LSTM） | 13 页 | [横向实验手册 PDF](output/pdf/9.2-长短期记忆网络（LSTM）-实验手册.pdf) |
| 9.3 深度循环神经网络 | 12 页 | [横向实验手册 PDF](output/pdf/9.3-深度循环神经网络-实验手册.pdf) |
| 9.4 双向循环神经网络 | 9 页 | [横向实验手册 PDF](output/pdf/9.4-双向循环神经网络-实验手册.pdf) |
| 9.5 机器翻译与数据集 | 9 页 | [横向实验手册 PDF](output/pdf/9.5-机器翻译与数据集-实验手册.pdf) |
| 9.6 编码器-解码器架构 | 9 页 | [横向实验手册 PDF](output/pdf/9.6-编码器-解码器架构-实验手册.pdf) |
| 9.7 序列到序列学习（seq2seq） | 12 页 | [横向实验手册 PDF](output/pdf/9.7-序列到序列学习（seq2seq）-实验手册.pdf) |
| 9.8 束搜索 | 11 页 | [横向实验手册 PDF](output/pdf/9.8-束搜索-实验手册.pdf) |
| 10.1 注意力提示 | 8 页 | [横向实验手册 PDF](output/pdf/10.1-注意力提示-实验手册.pdf) |
| 10.2 注意力汇聚：Nadaraya-Watson 核回归 | 9 页 | [横向实验手册 PDF](output/pdf/10.2-注意力汇聚：Nadaraya-Watson 核回归-实验手册.pdf) |
| 10.3 注意力评分函数 | 9 页 | [横向实验手册 PDF](output/pdf/10.3-注意力评分函数-实验手册.pdf) |
| 10.4 Bahdanau 注意力 | 9 页 | [横向实验手册 PDF](output/pdf/10.4-Bahdanau 注意力-实验手册.pdf) |
| 10.5 多头注意力 | 8 页 | [横向实验手册 PDF](output/pdf/10.5-多头注意力-实验手册.pdf) |
| 10.6 自注意力和位置编码 | 9 页 | [横向实验手册 PDF](output/pdf/10.6-自注意力和位置编码-实验手册.pdf) |
| 10.7 Transformer | 12 页 | [横向实验手册 PDF](output/pdf/10.7-Transformer-实验手册.pdf) |
| 11.1 优化和深度学习 | 8 页 | [横向实验手册 PDF](output/pdf/11.1-优化和深度学习-实验手册.pdf) |
| 11.2 凸性 | 9 页 | [横向实验手册 PDF](output/pdf/11.2-凸性-实验手册.pdf) |
| 11.3 梯度下降 | 9 页 | [横向实验手册 PDF](output/pdf/11.3-梯度下降-实验手册.pdf) |
| 11.4 随机梯度下降 | 9 页 | [横向实验手册 PDF](output/pdf/11.4-随机梯度下降-实验手册.pdf) |
| 11.5 小批量随机梯度下降 | 9 页 | [横向实验手册 PDF](output/pdf/11.5-小批量随机梯度下降-实验手册.pdf) |
| 11.6 动量法 | 9 页 | [横向实验手册 PDF](output/pdf/11.6-动量法-实验手册.pdf) |
| 11.7 AdaGrad 算法 | 8 页 | [横向实验手册 PDF](output/pdf/11.7-AdaGrad 算法-实验手册.pdf) |
| 11.8 RMSProp 算法 | 8 页 | [横向实验手册 PDF](output/pdf/11.8-RMSProp 算法-实验手册.pdf) |
| 11.9 Adadelta | 8 页 | [横向实验手册 PDF](output/pdf/11.9-Adadelta-实验手册.pdf) |
| 11.10 Adam 算法 | 9 页 | [横向实验手册 PDF](output/pdf/11.10-Adam 算法-实验手册.pdf) |
| 11.11 学习率调度器 | 10 页 | [横向实验手册 PDF](output/pdf/11.11-学习率调度器-实验手册.pdf) |
| 12.1 编译器和解释器 | 3 页 | [图解实验手册 PDF](output/pdf/12.1-编译器和解释器-实验手册.pdf) |
| 12.2 异步计算 | 3 页 | [图解实验手册 PDF](output/pdf/12.2-异步计算-实验手册.pdf) |
| 12.3 自动并行 | 3 页 | [图解实验手册 PDF](output/pdf/12.3-自动并行-实验手册.pdf) |
| 12.4 硬件 | 3 页 | [图解实验手册 PDF](output/pdf/12.4-硬件-实验手册.pdf) |
| 12.5 多GPU训练 | 3 页 | [图解实验手册 PDF](output/pdf/12.5-多GPU训练-实验手册.pdf) |
| 12.6 多GPU的简洁实现 | 3 页 | [图解实验手册 PDF](output/pdf/12.6-多GPU的简洁实现-实验手册.pdf) |
| 12.7 参数服务器 | 3 页 | [图解实验手册 PDF](output/pdf/12.7-参数服务器-实验手册.pdf) |
| 13.1 图像增广 | 3 页 | [图解实验手册 PDF](output/pdf/13.1-图像增广-实验手册.pdf) |
| 13.2 微调 | 3 页 | [图解实验手册 PDF](output/pdf/13.2-微调-实验手册.pdf) |
| 13.3 目标检测和边界框 | 3 页 | [图解实验手册 PDF](output/pdf/13.3-目标检测和边界框-实验手册.pdf) |
| 13.4 锚框 | 3 页 | [图解实验手册 PDF](output/pdf/13.4-锚框-实验手册.pdf) |
| 13.5 多尺度目标检测 | 3 页 | [图解实验手册 PDF](output/pdf/13.5-多尺度目标检测-实验手册.pdf) |
| 13.6 目标检测数据集 | 3 页 | [图解实验手册 PDF](output/pdf/13.6-目标检测数据集-实验手册.pdf) |
| 13.7 单发多框检测（SSD） | 3 页 | [图解实验手册 PDF](output/pdf/13.7-单发多框检测（SSD）-实验手册.pdf) |
| 13.8 区域卷积神经网络（R-CNN）系列 | 3 页 | [图解实验手册 PDF](output/pdf/13.8-区域卷积神经网络（R-CNN）系列-实验手册.pdf) |
| 13.9 语义分割和数据集 | 3 页 | [图解实验手册 PDF](output/pdf/13.9-语义分割和数据集-实验手册.pdf) |
| 13.10 转置卷积 | 3 页 | [图解实验手册 PDF](output/pdf/13.10-转置卷积-实验手册.pdf) |
| 13.11 全卷积网络 | 3 页 | [图解实验手册 PDF](output/pdf/13.11-全卷积网络-实验手册.pdf) |
| 13.12 风格迁移 | 3 页 | [图解实验手册 PDF](output/pdf/13.12-风格迁移-实验手册.pdf) |
| 13.13 实战Kaggle比赛：图像分类（CIFAR-10） | 3 页 | [图解实验手册 PDF](output/pdf/13.13-实战Kaggle比赛：图像分类（CIFAR-10）-实验手册.pdf) |
| 13.14 实战Kaggle比赛：狗的品种识别（ImageNet Dogs） | 3 页 | [图解实验手册 PDF](output/pdf/13.14-实战Kaggle比赛：狗的品种识别（ImageNet%20Dogs）-实验手册.pdf) |
| 14.1 词嵌入（word2vec） | 3 页 | [图解实验手册 PDF](output/pdf/14.1-词嵌入（word2vec）-实验手册.pdf) |
| 14.2 近似训练 | 3 页 | [图解实验手册 PDF](output/pdf/14.2-近似训练-实验手册.pdf) |
| 14.3 用于预训练词嵌入的数据集 | 3 页 | [图解实验手册 PDF](output/pdf/14.3-用于预训练词嵌入的数据集-实验手册.pdf) |
| 14.4 预训练word2vec | 3 页 | [图解实验手册 PDF](output/pdf/14.4-预训练word2vec-实验手册.pdf) |
| 14.5 全局向量的词嵌入（GloVe） | 3 页 | [图解实验手册 PDF](output/pdf/14.5-全局向量的词嵌入（GloVe）-实验手册.pdf) |
| 14.6 子词嵌入 | 3 页 | [图解实验手册 PDF](output/pdf/14.6-子词嵌入-实验手册.pdf) |
| 14.7 词的相似性和类比任务 | 3 页 | [图解实验手册 PDF](output/pdf/14.7-词的相似性和类比任务-实验手册.pdf) |
| 14.8 来自Transformers的双向编码器表示（BERT） | 3 页 | [图解实验手册 PDF](output/pdf/14.8-来自Transformers的双向编码器表示（BERT）-实验手册.pdf) |
| 14.9 用于预训练BERT的数据集 | 3 页 | [图解实验手册 PDF](output/pdf/14.9-用于预训练BERT的数据集-实验手册.pdf) |
| 14.10 预训练BERT | 3 页 | [图解实验手册 PDF](output/pdf/14.10-预训练BERT-实验手册.pdf) |
| 15.1 情感分析及数据集 | 3 页 | [图解实验手册 PDF](output/pdf/15.1-情感分析及数据集-实验手册.pdf) |
| 15.2 情感分析：使用循环神经网络 | 3 页 | [图解实验手册 PDF](output/pdf/15.2-情感分析：使用循环神经网络-实验手册.pdf) |
| 15.3 情感分析：使用卷积神经网络 | 3 页 | [图解实验手册 PDF](output/pdf/15.3-情感分析：使用卷积神经网络-实验手册.pdf) |
| 15.4 自然语言推断与数据集 | 3 页 | [图解实验手册 PDF](output/pdf/15.4-自然语言推断与数据集-实验手册.pdf) |
| 15.5 自然语言推断：使用注意力 | 3 页 | [图解实验手册 PDF](output/pdf/15.5-自然语言推断：使用注意力-实验手册.pdf) |
| 15.6 针对序列级和词元级应用微调BERT | 3 页 | [图解实验手册 PDF](output/pdf/15.6-针对序列级和词元级应用微调BERT-实验手册.pdf) |
| 15.7 自然语言推断：微调BERT | 3 页 | [图解实验手册 PDF](output/pdf/15.7-自然语言推断：微调BERT-实验手册.pdf) |
| 16.1 使用Jupyter Notebook | 3 页 | [图解实验手册 PDF](output/pdf/16.1-使用Jupyter%20Notebook-实验手册.pdf) |
| 16.2 使用Amazon SageMaker | 3 页 | [图解实验手册 PDF](output/pdf/16.2-使用Amazon%20SageMaker-实验手册.pdf) |
| 16.3 使用Amazon EC2实例 | 3 页 | [图解实验手册 PDF](output/pdf/16.3-使用Amazon%20EC2实例-实验手册.pdf) |
| 16.4 选择服务器和GPU | 3 页 | [图解实验手册 PDF](output/pdf/16.4-选择服务器和GPU-实验手册.pdf) |
| 16.5 为本书做贡献 | 3 页 | [图解实验手册 PDF](output/pdf/16.5-为本书做贡献-实验手册.pdf) |
| 16.6 d2l API 文档 | 3 页 | [图解实验手册 PDF](output/pdf/16.6-d2l%20API%20文档-实验手册.pdf) |

一百二十份包含原理、代码示例、结果解释与综合练习，嵌入中文字体并提供章节书签和页码。2.2 附有预处理数据；2.3–2.5 配有原理图及模型计算；2.6 配有频率收敛、贝叶斯更新、条件独立和均值方差四张图，贯通抽样与条件判断。2.7 通过查阅工具、签名解释和最小实验贯通整节。3.1 配有训练、正态分布、损失与网络四张图，并对照最小二乘和梯度下降。3.2 配有尾批、训练与学习率三张图，逐步组织生成器和手写 SGD。3.3 配有训练、实现对照与离群值三张图，贯通 DataLoader、Linear、MSELoss、SGD；同批对照核对损失尺度，并说明教材 Huber 公式与 SmoothL1Loss 的关系。3.4 配有得分与概率、交叉熵与温度、训练、分类区域与测试计数四张图，覆盖标签、梯度、信息论及全部节末拓展。3.5 配有十类样本、像素与 Resize、批次形状及性能对照四张图，使用本机已有 Fashion-MNIST 完成真实读取。3.6 配有训练、正确/错误预测、混淆矩阵与权重四张图，手写稳定交叉熵、SGD、累加统计和完整真实图像训练。3.7 配有组件、正式训练、调参与延长轮数四图，对应 Flatten、Linear、CrossEntropyLoss、SGD；附同起点逐步等价核对及教材两道练习。4.1 配有网络、激活及梯度、训练、分类区域、分段仿射五图，含三模型XOR对照和全部教材练习，区分通用近似、优化和泛化。4.2配有前向、真实训练、预测及子集搜索四图，手写Parameter模型与max-ReLU，核对原点约定并完成九组/18检查点有限搜索。4.3配有模块、正式训练、三类实验与初始化尺度四图；激活对照共用完全相同初值，九方案限定子集比较深度/学习率、激活和初始化。4.4配有数据职责与五折、SGD、拟合曲线、次数/数据量、缩放五图；区分容量、优化与数值问题，覆盖全部四道教材练习。4.5配有惩罚几何、正式训练、λ扫描和偏置分组四图；对齐半MSE/完整MSE、核对四种SGD写法，补充L1、Frobenius、MAP先验与全部六题。4.6配有掩码、条件矩、正式训练、子集比较与激活方差五图；覆盖模式切换、十一方案、两种替代噪声及全部七题。4.7配有无偏置/隐藏偏置计算图、梯度分支、三路径训练、保存内存与Hessian六图；手写反传、autograd和框架SGD同起点对齐，覆盖全部五题。4.8配有标量链、矩阵连乘、逐层尺度、初始化API、对称/LARS、真实训练六图；区分方差与二阶矩、Xavier折中与稳定保证，完整覆盖四题。4.9配有协变量模型、域密度比、风险/ESS、标签比例、概念/在线、反馈/分组六图；涵盖三类偏移、带域先验修正的加权训练、标签矩阵归一化及全部四题。4.10配有流程、价格、预处理、五折比较、训练、预测和非随机缺失七图；真实数据折内预处理、八候选/40折训练、完整预测导出与六题一并准备。5.1配有块结构、注册、动态计算、独立/共享实例与训练五图；覆盖自定义、顺序、平行、嵌套、buffer和三道教材练习。5.2配有参数路径、初始化分布、共享梯度、训练及参数/梯度范数五图；覆盖快照、嵌套参数、内置/自定义初始化、绑定训练与全部四题。5.3配有形状确定流程、三种构造时机和同起点训练三图，覆盖Linear/LazyLinear、部分物化、试运行、尺寸变化、随机顺序与三题。5.4配有中心化、二次层训练和单边频谱三图，覆盖参数注册、梯度路径与两道教材练习。5.5配有续训对照图，覆盖张量保存、恢复预测、检查点和部分复用。5.6配有本机计时对照图，覆盖设备、模型训练、跨设备恢复、同步计时和四道教材练习。6.1 配有 L 形扫描响应和跨位置预测误差两图，覆盖卷积核推导、通道和六道教材练习。6.2 采用横向双栏实验手册，配有滑窗、边缘、训练和感受野四图。

6.1、6.2、6.3 已按连贯教学要求覆盖重写，分别为 10、11、12 页。每节先讲原理与前后联系，再给出完整跟做代码、运行命令、预期输出、结果解释、单项参数对照和分阶段综合练习。原理配图共十张，三个演示与三个练习入口一并更新。

6.4、6.5 各新增 12 页横向手册和四张图。6.4 包含 1×1 映射的 120 步训练、矩阵/梯度核对和六道教材题。6.5 包含填充、通道独立、最大值并列梯度、位置移动、替代汇聚与卷积到汇聚的完整数据流。

6.6 新增 20 页横向手册与五张图。正式 LeNet 有 61706 参数，Fashion-MNIST 十轮测试 82.55%；九候选只用 2000/1000 子集比较验证 CE，MNIST 预定双方案各五轮。含两层真实激活、八处留空练习及完整跟做代码。

PDF 由 `tools/build_study_pdfs.py` 使用现有文档工具环境生成，不需要修改 openmmlab。用 `--section` 加节号分别重建，例如 `--section 15.1`。原始教材仍不纳入 Git；只允许上述学习 PDF 同步。

2.1–2.7 PDF原位置的本地删除均保留、不提交，GitHub存档仍在。2.6/2.7在4.5制作期间移入既有output/pdf/D归档，字节与移动前一致；旧删除的检测历史见AGENTS.md。已有4.3代码修改、2.7帮助记录修改和未跟踪02_whole_process.py均保留，不纳入本节提交。

2026-11-02另检测到3.1 PDF原位置本地删除，保留不恢复/不暂存，GitHub存档链接见表。已有.vscode/settings.json及3.1指标/向量化报告修改也保持原字节，不纳入新课提交。

7.1 新增22页横向手册与六张图，完整教材结构46764746参数、单图938146176次权重乘法。配套含十五轮正式训练（第10/15轮测试87.83%/89.48%）、八组子集验证、GPU计时/显存统计与八处待填练习。看到子集C优化不足后，追加原始28模型lr=.1完整十五轮，60874参数、测试90.08%，明确作为验证反馈后的追加实测记录。张量先float/255再按批插值，不预存全部224图；原始数据继续只读。

7.2 新增22页横向手册与七张图，先读前12页连贯原理和实际结果，再从第13页操作。完整VGG-11有128806154参数；教材通道/4仍保留4096/4096隐藏层，224与96输入各十轮4220更新，测试91.65%/90.45%。四组平衡2000/1000子集实验改用256/128小分类头，二十轮只读验证集；GPU短测独立统计时间与分配峰值，不把乘法数直接当加速比。八处练习留空，下一节为7.3 NiN（教材PDF277/正文259）。

7.3 新增22页横向手册与八张图，前12页原理和实际结果，第13页起逐段操作。教材NiN有12个Conv、0个Linear、1992166参数；224输入、SGD .1、十轮4220更新，测试7115/10000=71.15%。保留末端ReLU与实际优化困难；验证集中类别1/4从未被预测，但响应并非完全死亡。七个固定候选分别比较学习率、1×1数量、末块宽度和最后ReLU，不读测试。小网络跟做与练习3606参数、三轮15更新。下一节7.4 GoogLeNet从PDF281/正文263开始。

7.4 新增25页横向手册和八张图，前15页原理与结果，第16页开始操作。九个Inception共57Conv加1Linear，5977530参数；96输入单图276066304次权重乘法，十轮4220更新、测试88.46%。六组受控思想变体覆盖BN、两3×3、标签平滑、投影残差和去降维，不冒称完整官方后继架构；当前子集末轮CE选B，验证86.7%，不读测试。最小合法尺寸1×1与实际分类用途分开解释。小网络1410参数、三轮15更新。下一节7.5批量规范化（PDF286/正文268）。


7.5 新增30页横向手册和十张图，前19页连贯原理与实际结果，第20页开始操作。正式无padding的LeNet为44878参数，28→24→12→8→4，Flatten256；手写/框架BN同初始完整状态。四个固定十轮方案各2110更新/尾240，BN两者测试同为85.30%，无BN lr.1/lr1为53.49%/79.88%。测试曲线仅在预定1/5/10轮读取，十五个2000/1000子集候选仅比较末轮验证CE，L无仿射最低，不称普适结论。小网6850参数、三轮15更新/尾5、恢复差0；教材原函数的梯度开关及移动方差口径与正式实现分开解释。下一节7.6 ResNet从PDF293/正文275开始。

7.6 新增27页手册及11图。ResNet-18在96输入的 Fashion-MNIST 上训练十轮，末轮测试9190/10000（91.90%）。八组固定子集对照比较普通/残差18和34、瓶颈、预激活、学习率与末BN置零。第19页开始跟做，两类块构成1402参数小网络。下一节为7.7 DenseNet（教材PDF301/正文283）。

7.7 新增24页手册和8幅图。教学DenseNet 758226参数，十轮末轮测试90.88%。完成六组验证、96/224显存及激活重算短测、BC结构检查、房价MLP五折。第17页起跟做965参数的小网络。下一节8.1序列模型（教材PDF308/正文290）。

8.1 新增23页手册和7幅图。带噪正弦MLP在CPU训练5轮190步，测试滚动单步RMSE .217437，固定测试起点上的闭环h64 RMSE .746654。提供四种测试预测方式、八组验证候选、无噪正弦递推及独立NumPy核对。第16页起跟做。下一节为8.2文本预处理（教材PDF316/正文298）。

8.2 新增19页手册和5幅图。核对3,221行、170,580个字符索引和28项字符词表。比较8档最低词频与训练前缀上的80次BPE合并。第13页起跟做。下一节为8.3语言模型和数据集（教材PDF321/正文303）。

8.3 新增22页手册和5幅图。三阶 Zipf 拟合、20个验证配置和五项冻结测试，低阶先验三元测试困惑度108.504。10,000字符按(32,35)组织成8批，核对同行连续性、偏移覆盖和句尾掩码。第15页起跟做。下一节为8.4循环神经网络（教材PDF330/正文312）。

8.4 新增18页手册和5幅图。真实字符首批核对(32,35,28)得分与均匀PPL 28。六步配对记忆任务，状态递推答对16/16，测试时断开状态降为8/16。第12页起跟做。下一节8.5从零实现（教材PDF335/正文317）。

8.5 新增22页手册与4幅图，顺序和随机各训练100轮800次更新，固定末轮测试PPL 8.595807/8.539547。13组候选仅用验证，含压力条件下的梯度裁剪和 ReLU 对照。第15页开始跟做。下一节8.6从教材PDF343、正文325开始。

8.6 新增19页手册和五幅图。同初值五次浮点双精度更新核对，正式100轮800次、测试PPL 8.627747。包含CPU/CUDA计时、短语料过拟合、层数对照和8.1实数序列预测。第13页开始跟做，下一节8.7从教材PDF347、正文329开始。

8.7 新增20页手册和五图。手写倒序梯度、自动求导与156处中心差分对齐，枚举随机截断并核对两档方差。20步延迟任务对照首步梯度，原书四跨度各120次更新。第14页开始五段跟做，下一节9.1从教材PDF353、正文335开始。

## 第 11 章优化算法的复现命令

1. 用 VS Code 打开项目工作区，选择已有 openmmlab 解释器。
2. 按 11.1–11.11 顺序阅读手册。各册首页列教材范围，正文标出跟做起点。
3. 按 F5 选择本节“完整演示”，或在项目根目录执行下列命令。
4. 在项目 `tmp/` 建跟做文件，完成 `exercises/ch11/` 同名练习的八处 TODO。

```powershell
$pythonPath = 'D:/Anaconda/envs/openmmlab/python.exe'
$env:PYTHONUTF8 = '1'
& $pythonPath lessons/ch11/01_optimization_deep_learning.py --guided
& $pythonPath lessons/ch11/02_convexity.py --guided
& $pythonPath lessons/ch11/03_gradient_descent.py --guided
& $pythonPath lessons/ch11/04_stochastic_gradient_descent.py --guided
& $pythonPath lessons/ch11/05_minibatch_sgd.py --guided
& $pythonPath lessons/ch11/06_momentum.py --guided
& $pythonPath lessons/ch11/07_adagrad.py --guided
& $pythonPath lessons/ch11/08_rmsprop.py --guided
& $pythonPath lessons/ch11/09_adadelta.py --guided
& $pythonPath lessons/ch11/10_adam.py --guided
& $pythonPath lessons/ch11/11_lr_schedulers.py --guided
```

11.5–11.10 使用教材 Airfoil，首次缺文件时加 `--download`。11.7、11.8、11.11 也使用本地 Fashion-MNIST。省略 `--guided` 看完整 JSON，`--record` 保存正式记录。运行 `tools/build_ch11_figures.py` 重建图。[第 11 章实验与验证](reports/ch11/verification.md) · [第 10 章实验与验证](reports/ch10/verification.md)

4.10 的 1459 行[房价预测 CSV](reports/ch04/4_10_submission.csv)仍可用于后续实战。线上分数待实际提交后记录。学习反馈见 learning_log.md。

解释器已经指定为已有的 `openmmlab` 环境：`D:/Anaconda/envs/openmmlab/python.exe`。第一次打开若提示选择解释器，选择 `openmmlab`。

本机 Fashion-MNIST 原始文件已核对官方归档 MD5、解压内容 SHA-256 和 IDX 头。项目 `data/` 中的硬链接与已有文件共享存储，不额外复制约 52.4 MiB 原始像素文件；这些文件只用于读取。机器相关来源保存在被忽略的本地记录中，数据不会提交 GitHub。其他电脑需要先准备自己的数据；`tools/prepare_fashion_mnist.py --source <已有数据根目录>` 可校验并在同一文件系统建立硬链接。

6.6 为教材迁移题从 torchvision 标准镜像准备 MNIST，官方 MD5 已核对，数据只保存在 `data/MNIST/raw/`；教师主程序离线读取。

默认读取使用 `num_workers=0`。3.5 演示另测 0/2/4 个加载进程与批量大小，Windows 入口已加 main 保护；重复运行 3.5 可用 `--skip-worker-benchmark`。4.1先用XOR解释原理，4.2/4.3使用真实图像；像素在内存做固定转换，原始文件不改写。4.3当时的正式训练与逐轮评估约15.74秒，额外实验另计；4.4/4.5使用人工回归数据，4.6再回到已有图像分类，4.7用人工分类逐项检查反向传播，4.8继续用人工分类比较初始化，4.9使用人工跨域回归、分类和在线数据，4.10使用真实房价表格。图像示例来自 Fashion-MNIST，许可保存在 `docs/references/fashion_mnist_LICENSE.txt`。

## 文件各自做什么

| 文件或目录 | 用途 |
| --- | --- |
| `docs/ch06/01_from_dense_to_conv.md` | 6.1 原理与操作指导 |
| `docs/ch06/02_image_convolution.md` | 6.2 原理与操作指导 |
| `docs/ch06/03_padding_and_stride.md` | 6.3 原理与操作指导 |
| `docs/ch06/04_channels.md` | 6.4 原理与操作指导 |
| `docs/ch06/05_pooling.md` | 6.5 原理与操作指导 |
| `docs/ch06/06_lenet.md` | 6.6 完整原理、实际结果与操作复现 |
| `lessons/ch06/` | 6.1-6.6 统一演示，支持中文导读与实测记录 |
| `docs/ch07/01_alexnet.md` | 7章导读、7.1原理、结果与操作复现 |
| `lessons/ch07/01_alexnet.py` | 完整AlexNet、八方案、原始28全量追加及GPU计时入口 |
| `exercises/ch07/01_alexnet.py` | 原始28小CNN练习，八处待填 |
| `docs/ch07/02_vgg.md` | 7.2 连贯原理、实际结果和逐段操作 |
| `lessons/ch07/02_vgg.py` | VGG结构、224/96训练、四组子集实验及GPU短测 |
| `exercises/ch07/02_vgg.py` | 三块28输入小网络练习，八处待填 |
| `docs/ch07/03_nin.md` | 7.3 连贯原理、实际结果和操作复现 |
| `lessons/ch07/03_nin.py` | 完整NiN、七候选及训练/预测资源入口 |
| `exercises/ch07/03_nin.py` | 三块28输入NiN小练习，八处待填 |
| `docs/ch08/01_sequence_models.md` | 8.1 连贯原理、实测对照与五段跟做 |
| `lessons/ch08/01_sequence_models.py` | 按时间拟合，滚动、闭环与直接多步 |
| `exercises/ch08/01_sequence_models.py` | 8.1 综合练习，八处待填 |
| `docs/ch08/02_text_preprocessing.md` | 8.2 连贯原理、实测对照与五段跟做 |
| `lessons/ch08/02_text_preprocessing.py` | 阅读语料、构建词表、词频扫描与子词切分 |
| `exercises/ch08/02_text_preprocessing.py` | 8.2 综合练习，八处待填 |
| `docs/ch08/03_language_models.md` | 8.3 原理、指标与五段跟做 |
| `lessons/ch08/03_language_models.py` | n 元计数、验证对照和序列读取器 |
| `exercises/ch08/03_language_models.py` | 8.3 综合练习，八处待填 |
| `docs/ch08/04_recurrent_neural_networks.md` | 8.4 原理、结果与五段跟做 |
| `lessons/ch08/04_recurrent_neural_networks.py` | 循环前向、字符形状与延迟记忆对照 |
| `exercises/ch08/04_recurrent_neural_networks.py` | 8.4 综合练习，八处待填 |
| `docs/ch08/05_rnn_scratch.md` | 8.5 原理、训练对照和五段跟做 |
| `lessons/ch08/05_rnn_scratch.py` | 手写循环、梯度裁剪、采样与生成 |
| `exercises/ch08/05_rnn_scratch.py` | 8.5 综合练习，八处待填 |
| `docs/ch08/06_rnn_concise.md` | 8.6 原理、训练与五段跟做 |
| `lessons/ch08/06_rnn_concise.py` | 框架 RNN、等价实验和实数回归 |
| `exercises/ch08/06_rnn_concise.py` | 8.6 综合练习，八处待填 |
| `docs/ch08/07_bptt.md` | 8.7 推导、实验与五段跟做 |
| `lessons/ch08/07_bptt.py` | 完整、固定和随机截断的对照 |
| `exercises/ch08/07_bptt.py` | 8.7 综合练习，八处待填 |
| `docs/ch09/` | 9.1–9.8 原理、实验与分段跟做 |
| `lessons/ch09/` | 八节完整入口，包含门控、双向网络及英法翻译流水线 |
| `exercises/ch09/` | 第 9 章综合练习，每节八处待填 |
| `docs/ch10/` | 七节注意力讲义源稿、实测与跟做 |
| `lessons/ch10/` | 注意力原语、七节正式演示与翻译训练对照 |
| `exercises/ch10/` | 七节综合练习，每节八处待填 |
| `docs/ch11/` | 11 节优化讲义源稿、复现和对照 |
| `lessons/ch11/` | 正式演示、Airfoil 数据及手写优化器 |
| `exercises/ch11/` | 11 节综合练习，每节八处待填 |
| `docs/ch07/07_densenet.md` | 7.7 连贯原理、实测对照与五段跟做 |
| `lessons/ch07/07_densenet.py` | 教材模型、论文BC结构、训练、对照和短测 |
| `exercises/ch07/07_densenet.py` | 稠密块与过渡层综合练习，八处待填 |
| `docs/ch07/06_resnet.md` | 7.6 连贯原理、真实结果与五段跟做 |
| `lessons/ch07/06_resnet.py` | ResNet变体、正式训练、验证候选与GPU短测 |
| `exercises/ch07/06_resnet.py` | 同形与投影残差块综合练习，八处待填 |
| `docs/ch07/05_batch_norm.md` | 7.5 连贯原理、真实结果与六段跟做 |
| `lessons/ch07/05_batch_norm.py` | 手写/框架BN、四完整方案与十五验证候选 |
| `exercises/ch07/05_batch_norm.py` | 小CNN综合练习，八处待填 |
| `docs/ch07/04_googlenet.md` | 7.4 连贯原理、实验结果和逐段操作 |
| `lessons/ch07/04_googlenet.py` | 完整GoogLeNet、六候选与GPU资源入口 |
| `exercises/ch07/04_googlenet.py` | 两个Inception小练习，八处待填 |
| `exercises/ch06/` | 第6章分阶段综合练习，每节八处待填 |
| `datasets/ch02/`、`datasets/ch03/`、`datasets/ch04/` | 预处理、回归、分类及XOR人工训练/验证/测试CSV |
| `data/FashionMNIST/raw/` | 本地官方图像数据，已排除 Git；四个硬链接复用现有存储 |
| `data/MNIST/raw/` | 6.6 数字识别迁移数据，本地保存，已排除 Git |
| `reports/ch02/figures/`、`reports/ch03/figures/`、`reports/ch04/figures/`、`reports/ch05/figures/`、`reports/ch06/figures/`、`reports/ch07/figures/` | 已讲章节的原理图和实验曲线 |
| `docs/roadmap.md` | 全书路线和 PDF 页码 |
| `lessons/` | 讲解示例 |
| `exercises/` | 自己动手写的练习 |
| `notes/` | 自己的答案和理解 |
| `progress.md` | 当前进度与下一步 |
| `learning_log.md` | 每回合的讲解位置、真实问答和反馈 |
| `reports/` | 同步 GitHub 的实验指标、曲线与观察 |
| `tools/` | 环境检查与训练验证，暂时不需要读懂 |
| `scripts/` | 选择已有环境和 Git 同步 |
| `artifacts/` | 训练生成的曲线、指标、模型，只保存在本地 |

后续每次以完整小节或较大的主题块推进，集中讲原理、整合程序、统一实践和反馈，不再将单个函数拆成多轮。下一块为7.5批量规范化（PDF286/正文268）。旧练习的未验证状态保留，教师运行不记作用户掌握。

## 环境和验证

项目复用本机已有的 Conda `openmmlab` 环境：Python 3.8.20、PyTorch 2.4.1+cu121、NumPy 1.23.5、pandas 2.0.3、Matplotlib 3.7.2。GPU 为 RTX 4060 Laptop GPU。按照用户要求，不额外安装或升级软件。

已经建立环境的电脑可在项目终端运行：

```powershell
& 'D:\Anaconda\envs\openmmlab\python.exe' tools/check_environment.py
& 'D:\Anaconda\envs\openmmlab\python.exe' tools/smoke_train.py --device cpu
& 'D:\Anaconda\envs\openmmlab\python.exe' tools/smoke_train.py --device cuda
```

最后两条是安装验证用的小型线性回归训练，不要求现在读懂，也不算完成教材第 3 章。训练结果在 `artifacts/smoke/`。

换电脑或选择别的已有环境时，提供解释器路径：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/use_environment.ps1 -PythonPath 'D:\Anaconda\envs\openmmlab\python.exe'
```

该脚本只检查已有环境、设置 VS Code 和保存本机路径，不安装任何软件。`requirements-observed.txt` 记录当前用到的库版本，供排查和比较，暂时不需要执行安装命令。

## 保存和同步

代码和笔记保存到 [GitHub 私有仓库 d2l-learning](https://github.com/yiquchenxiao2549009739/d2l-learning)；工具缓存、原 PDF、数据集、模型和个人配置不会提交。

每个教学回合，我会记录你的回答、讲解、反馈、代码练习、实际实验结果和下一步，完成 Git 提交与推送。已生成的讲解文件记录本回合内容；后续回答在下一回合补入日志。不将尚未作答的内容写成已掌握。

`reports/` 保存用于学习复盘的指标、曲线和实验观察；大型原始数据、完整模型与缓存留在本地。

你在 VS Code 自己修改后，也可以在项目终端执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/sync.ps1 -Message "learn: finish Python variable practice"
```

该脚本先检查当前分支和远端，再提交修改并推送；分支有未合并的远端更新时会停下。发生冲突时请把提示发给我。

## 教材与参考

教材为用户提供的《动手学深度学习》Release 2.0.0（2023-08-18，797 个 PDF 页面）。原教材保留在原位置，本项目保存本地路径配置与章节索引，不复制全文。

- [教材在线版](https://zh.d2l.ai/)
- [PyTorch 官方版本安装命令](https://pytorch.org/get-started/previous-versions/)

跟随纸书时请区分印刷页码与 PDF 页码，详见路线表。

7.5交付核对时发现6.1旧PDF已移入本地output/pdf/D，SHA-256与开课基线一致；保留原路径的本地删除和D内文件，不恢复或纳入本节提交，GitHub存档仍在。
