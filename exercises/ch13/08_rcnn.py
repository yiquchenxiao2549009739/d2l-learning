"""13.8 区域卷积神经网络（R-CNN）系列。先观察结果，在下面填一个数或表达式。"""

print("把三个区域分别汇聚成 2×2，特征只有一个通道。共输出多少个数？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 3 * 2 * 2:
    print("核对通过。固定输出尺寸让不同大小的区域可以一起处理。")
else:
    print("每个区域都得到同样大小的输出。")
