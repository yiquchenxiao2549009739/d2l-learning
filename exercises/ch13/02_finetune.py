"""13.2 微调。先观察结果，在下面填一个数或表达式。"""

print("只分热狗和非热狗，使用两个类别分数。线性层输出宽度填多少？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == len(['热狗','非热狗']):
    print("核对通过。分类头的输出宽度由新任务决定。")
else:
    print("每一个候选类别对应一个分数。")
