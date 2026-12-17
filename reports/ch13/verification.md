# 第 13 章 · 计算机视觉实验记录

[整章导读](../../README.md) · [离线看图页](index.html) · [演示程序](../../lessons/ch13/) · [随堂练习](../../exercises/ch13/)

## 先看一次预测怎样变准

用浏览器打开本地的 `reports/ch13/index.html`，选 [13.7 单发多框检测](index.html#s7)。青色实线是标注，黄色虚线是预测。切到训练一轮的对照，再看十二轮，先找出黄色框从哪里移到了哪里。两个矩形重叠的面积占它们共同覆盖面积的比例就是 IoU。完全重合时为 1，完全分开时为 0。

想亲自复现，在项目根目录打开 PowerShell。先跑一轮，再运行默认的十二轮。两次从相同初始条件开始。若还没准备图片和权重，可先运行 `lessons/ch13/10_transpose.py`，它只用四个数。

```powershell
$py = 'D:/Anaconda/envs/openmmlab/python.exe'
& $py lessons/ch13/07_ssd.py --epochs 1
& $py lessons/ch13/07_ssd.py --guided
```

普通运行更新 `artifacts/ch13/figures/13_7.png` 和 `artifacts/ch13/13_7_metrics.json`。在交互终端会尝试打开“本次运行”。可点“默认”和“对照”查看讲义记录，点图放大。加 `--no-open` 只保存文件，加 `--cpu` 可在 CPU 上运行。换机器时把第一行换成自己的解释器路径。

## 每次只改一个条件

第一列打开完整讲义。参数列从默认值指向对照值。最后一列保留两组实测图和原始读数。

| 小节 | 参数 | 实测和判断依据 | 记录 |
| --- | --- | --- | --- |
| [13.1 图像增广](../../docs/ch13/01_augment.md) | `--crop` 70 → 45 | 中心裁剪后恢复到 500 × 400。两边各保留 70% 时面积剩 49%，改为 45% 时剩 20.25%。水平翻转两次逐像素还原。 | [默认图](figures/13_1.png) · [改参图](figures/13_1_compare.png) · [默认数据](13_1_metrics.json) · [改参数据](13_1_compare_metrics.json) |
| [13.2 微调](../../docs/ch13/02_finetune.md) | `--tail` 1 → 0 | 热狗训练目录中每类取前 120 张，96 张训练、24 张验证。六轮后两组都答对 43/48。微调末块时卷积权重最大变化 0.001914，冻结时为 0。 | [默认图](figures/13_2.png) · [改参图](figures/13_2_compare.png) · [默认数据](13_2_metrics.json) · [改参数据](13_2_compare_metrics.json) |
| [13.3 边界框](../../docs/ch13/03_boxes.md) | `--flip` 1 → 0 | 图宽 728。狗框左右边界从 [60, 378] 翻为 [350, 668]，宽仍是 318。角点与中心格式往返一致。 | [默认图](figures/13_3.png) · [改参图](figures/13_3_compare.png) · [默认数据](13_3_metrics.json) · [改参数据](13_3_compare_metrics.json) |
| [13.4 锚框与去重](../../docs/ch13/04_anchors.md) | `--nms` 50 → 90 | 人工设置两个狗框和一个猫框。狗框间 IoU 约 0.770。NMS 门槛从 0.50 提至 0.90，保留数从 2 变成 3。训练匹配另算。 | [默认图](figures/13_4.png) · [改参图](figures/13_4_compare.png) · [默认数据](13_4_metrics.json) · [改参数据](13_4_compare_metrics.json) |
| [13.5 多尺度检测](../../docs/ch13/05_scales.md) | `--grid` 8 → 4 | 固定两个目标，改变细网格密度。候选总数从 68 降到 20，小目标在细网格上的最佳 IoU 从 0.81 降到约 0.29。 | [默认图](figures/13_5.png) · [改参图](figures/13_5_compare.png) · [默认数据](13_5_metrics.json) · [改参数据](13_5_compare_metrics.json) |
| [13.6 检测数据集](../../docs/ch13/06_bananas.md) | `--index` 0 → 1 | 从香蕉验证表取四张图。0.png 左上角从 (183,63) 变成 (91.5,31.5)，换成 1.png 后从 (26,86) 变成 (13,43)。相对位置保持不变。 | [默认图](figures/13_6.png) · [改参图](figures/13_6_compare.png) · [默认数据](13_6_metrics.json) · [改参数据](13_6_compare_metrics.json) |
| [13.7 SSD](../../docs/ch13/07_ssd.md) | `--epochs` 12 → 1 | 香蕉训练 384 张，验证 64 张。每图 320 个候选。训练检测头 12 轮和 1 轮时平均 IoU 分别为 0.589 和 0.133，达到 0.5 的有 50 张和 4 张。 | [默认图](figures/13_7.png) · [改参图](figures/13_7_compare.png) · [默认数据](13_7_metrics.json) · [改参数据](13_7_compare_metrics.json) |
| [13.8 R-CNN 系列](../../docs/ch13/08_rcnn.md) | `--mask` 50 → 90 | 手算两个区域各输出 2 × 2 个数。另对猫狗图运行 COCO 预训练 Mask R-CNN。像素门槛从 0.50 升至 0.90，狗的掩码从 119449 缩到 100784 像素，检测框保持不变。 | [默认图](figures/13_8.png) · [改参图](figures/13_8_compare.png) · [默认数据](13_8_metrics.json) · [改参数据](13_8_compare_metrics.json) |
| [13.9 语义分割](../../docs/ch13/09_masks.md) | `--index` 0 → 1 | 在 240 × 224 的标注图上，第一张两个行人合并后占 9.68%，第二张一个行人占 7.27%。最近邻缩放后检查类别编号。 | [默认图](figures/13_9.png) · [改参图](figures/13_9_compare.png) · [默认数据](13_9_metrics.json) · [改参数据](13_9_compare_metrics.json) |
| [13.10 转置卷积](../../docs/ch13/10_transpose.md) | `--stride` 1 → 2 | 输入和核都是 2 × 2。步幅 1 得到 3 × 3，中心是 4。步幅 2 得到 4 × 4。逐格数值与 PyTorch 一致，两次内积检验分别得到 228、432。 | [默认图](figures/13_10.png) · [改参图](figures/13_10_compare.png) · [默认数据](13_10_metrics.json) · [改参数据](13_10_compare_metrics.json) |
| [13.11 全卷积网络](../../docs/ch13/11_fcn.md) | `--epochs` 16 → 1 | 行人图 138 张训练、32 张验证。转置卷积把 10 × 12 放大到 160 × 192。16 轮时行人交并比为 141297 / 240707，约 58.70%。一轮时为 44.28%。 | [默认图](figures/13_11.png) · [改参图](figures/13_11_compare.png) · [默认数据](13_11_metrics.json) · [改参数据](13_11_compare_metrics.json) |
| [13.12 风格迁移](../../docs/ch13/12_style.md) | `--style` 100 → 0 | 固定 VGG16，更新像素 80 步。默认风格系数 10000，未加权的 Gram 差异从 0.00364 降到 0.00010。系数归零后，仍可测得风格差异 0.00241。 | [默认图](figures/13_12.png) · [改参图](figures/13_12_compare.png) · [默认数据](13_12_metrics.json) · [改参数据](13_12_compare_metrics.json) |
| [13.13 CIFAR-10 实战](../../docs/ch13/13_cifar.md) | `--augment` 1 → 0 | 教材 CIFAR-10 小包按类留出 200 张，800 张训练。12 轮后，训练用随机翻转和关闭翻转的验证准确率为 39% 和 44%。只测一个种子，不能推断翻转普遍有害。 | [默认图](figures/13_13.png) · [改参图](figures/13_13_compare.png) · [默认数据](13_13_metrics.json) · [改参数据](13_13_compare_metrics.json) |
| [13.14 犬种识别](../../docs/ch13/14_dogs.md) | `--temperature` 2 → 1 | 犬种小包每类留一张验证，880 张训练、120 张验证。温度从 2 调到 1，验证准确率同为 65%，交叉熵从 1.4647 变为 1.1724。 | [默认图](figures/13_14.png) · [改参图](figures/13_14_compare.png) · [默认数据](13_14_metrics.json) · [改参数据](13_14_compare_metrics.json) |

### 哪些结果可以比较

- **定位**　13.4 的分数和 13.5 的框由人为指定，便于手算。13.7 用冻结的 MobileNetV2 特征训练两个尺度的检测头。香蕉数据每图恰有一个目标，因此仅检查每图最高分预测框，结果不能当作完整检测评测中的 mAP。
- **分割**　13.9 和 13.11 用 Penn-Fudan 的行人实例标注，统一合并为行人和背景。教材里的 VOC 类别索引和忽略值另作讲解。13.11 先在整个验证集上分别累加交集与并集，再相除。只猜背景也能让像素准确率看起来很高，但行人的 IoU 会是零。
- **分类**　13.13 和 13.14 先在带标签部分划出验证集，评估完成后重新初始化，用全部 1000 张带标签图重训。导出的是教材小包无标签样本的预测，无法用它们计算测试分数。没有提交 Kaggle，也没有线上排名。

| 演示文件 | 默认 | 对照 | 核对方法 |
| --- | --- | --- | --- |
| CIFAR-10 | [翻转](13_13_demo.csv) | [不翻转](13_13_compare_demo.csv) | 5 个图像 ID 各出现一次，预测类别在十类词表中 |
| ImageNet Dogs | [温度 2](13_14_demo.csv) | [温度 1](13_14_compare_demo.csv) | 每行一个 ID 加 120 个概率。列顺序取自排序后的品种名，每行概率和接近 1 |

## 在新机器上准备材料

只读网页和 PDF 无需准备数据。实验读取本地文件，按要跑的小节取用即可。13.5、13.10 和全部随堂题无需图片或模型。此处的路径都从项目根目录算起。

1. 本机复用 Windows 下的 openmmlab，Python 3.8.20、PyTorch 2.4.1+cu121、torchvision 0.19.1、NumPy、Pillow 和 Matplotlib。13.2、13.7、13.8、13.11–13.14 在一张 RTX 4060 Laptop GPU 上运行，其余用 CPU。设备和种子写入每个 JSON，其他环境的末位数值可能略有不同。
2. 把下表 JPG、ZIP 直接放在 `data/ch13/`，保留文件名。四个 D2L 数据包均直接读取 ZIP 内的图像和标注，无需解压。模型权重优先在同一目录查找，也可复用 `~/.cache/torch/hub/checkpoints/` 的同名文件。[读取代码](../../lessons/ch13/data.py) 会在使用前逐文件校验，权重以 `weights_only=True` 加载。
3. 13.9 和 13.11 另需 [Penn-Fudan 行人数据](https://www.cis.upenn.edu/~jshi/ped_html/)（[原始 ZIP](https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip)）。解压后将图片和标注放到 `data/ch13/PennFudanPed/PNGImages/` 和 `data/ch13/PennFudanPed/PedMasks/`，各 170 个 PNG。例子为 `FudanPed00001.png` 配 `FudanPed00001_mask.png`。两目录下的 PNG 按相对路径字典序拼接文件内容，本机 SHA-256 为 `9a7e3dbcd95f30b509bce2f80664ec90b359d6c22f5cfbdd008d42ed5a8d317b`。

### 来源和文件指纹

图片来自 [D2L 配图](https://github.com/d2l-ai/d2l-en/tree/master/img)，压缩包来自 [D2L 中文版计算机视觉章](https://zh.d2l.ai/chapter_computer-vision/index.html) 所用的数据镜像，权重来自 [PyTorch 官方模型库](https://pytorch.org/vision/stable/models.html)。若数据镜像连接不稳定，可将域名替换为 `d2l-data.s3-accelerate.amazonaws.com`。请使用对应版本并核对文件名与指纹。

| 小节 | 原文件 | 校验值（图片、ZIP 用 SHA-1，权重用 SHA-256） |
| --- | --- | --- |
| 13.1 | [cat1.jpg](https://raw.githubusercontent.com/d2l-ai/d2l-en/master/img/cat1.jpg) | `f9c5b905d908b97eeeb64ff34a46fa8b143f88f8` |
| 13.3、13.4、13.8 | [catdog.jpg](https://raw.githubusercontent.com/d2l-ai/d2l-en/master/img/catdog.jpg) | `60b7d540db03eef6b9834329bccc4417ef349bf6` |
| 13.12 | [rainier.jpg](https://raw.githubusercontent.com/d2l-ai/d2l-en/master/img/rainier.jpg) | `b0193ffd8ecea1631ac1092130017b884faafa30` |
| 13.12 | [autumn-oak.jpg](https://raw.githubusercontent.com/d2l-ai/d2l-en/master/img/autumn-oak.jpg) | `bbe11f01403b9726bbc625589550e574fc45980a` |
| 13.6、13.7 | [banana-detection.zip](https://d2l-data.s3.amazonaws.com/banana-detection.zip) | `5de26c8fce5ccdea9f91267273464dc968d20d72` |
| 13.2 | [hotdog.zip](https://d2l-data.s3.amazonaws.com/hotdog.zip) | `fba480ffa8aa7e0febbb511d181409f899b9baa5` |
| 13.13 | [kaggle_cifar10_tiny.zip](https://d2l-data.s3.amazonaws.com/kaggle_cifar10_tiny.zip) | `2068874e4b9a9f0fb07ebe0ad2b29754449ccacd` |
| 13.14 | [kaggle_dog_tiny.zip](https://d2l-data.s3.amazonaws.com/kaggle_dog_tiny.zip) | `0cb91d09b814ecdc07b50f31f8dcad3e81d6a86d` |
| 13.2、13.7、13.11、13.14 | [mobilenet_v2-7ebf99e0.pth](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth) | `7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f` |
| 13.8 | [maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth) | `bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0` |
| 13.12 | [vgg16-397923af.pth](https://download.pytorch.org/models/vgg16-397923af.pth) | `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0` |

## 验证与更新

本机已分别执行 14 次默认实验和 14 次改参实验。再用普通模式重跑默认参数，14 份读数、14 幅图与 2 份 CSV 和归档文件逐字节一致。检查了预测 ID、类别顺序、概率和、14 份三页 PDF 的书签与配图，以及桌面和手机宽度下的离线阅读页。练习保持留空。以上记录用于核对程序，个人学习情况另记。

仅在维护讲义时使用 `--record` 覆盖对应参数的正式记录。若更新讲义或记录，核对文中数字后运行 `python tools/build_ch13_reader.py` 重建页面内容，再在现有文档环境中执行 `python tools/build_study_pdfs.py --section 13.7` 重建相应 PDF，节号可替换。
