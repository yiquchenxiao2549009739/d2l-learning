"""15.2 情感分析：使用循环神经网络。看图后，在下面填一个数或表达式。"""

print("单层双向 LSTM 每个方向的隐藏宽度是 32。拼接两份最终状态后，一条评论有多少个数？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 2 * 32:
    print("核对通过。拼接会增加特征宽度，批量大小不变。")
else:
    print("两个方向分别贡献一份完整摘要。")
