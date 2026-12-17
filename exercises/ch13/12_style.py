"""13.12 风格迁移。先观察结果，在下面填一个数或表达式。"""

print("若选中层有 8 个通道，特征图为 10×12，Gram 矩阵共有多少个元素？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 8 * 8:
    print("核对通过。空间位置已经被累加，留下的是通道与通道的关系。")
else:
    print("行数和列数都由通道数决定。")
