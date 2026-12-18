"""15.1 情感分析及数据集。看图后，在下面填一个数或表达式。"""

print("一行宽 6，实际读到 4 个词，其中 1 个是未知词。这一行有几个填充位置？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 6 - 4:
    print("核对通过。未知词保留了位置，填充才是空位。")
else:
    print("未知词也占一个有效位置。")
