"""14.9 用于预训练BERT的数据集。先观察结果，在下面填一个数或表达式。"""

print("一次选中 5 个预测位置，其中 3 个改成 [MASK]，1 个随机换词，1 个保留。要算多少个词的损失？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 3 + 1 + 1:
    print("核对通过。被选中就参与遮词损失，替换形式另算。")
else:
    print("先看目标行，哪些位置保存了原词编号？")
