"""13.14 实战Kaggle比赛：狗的品种识别（ImageNet Dogs）。先观察结果，在下面填一个数或表达式。"""

print("120 个品种各占一列，最前面另有 1 列 ID。每行共几列？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer-1 == 120:
    print("核对通过。概率列相加为 1，ID 不参与求和。")
else:
    print("别把 ID 混进参与 softmax 的类别。")
