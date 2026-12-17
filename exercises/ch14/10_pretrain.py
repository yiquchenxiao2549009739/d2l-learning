"""14.10 预训练BERT。先观察结果，在下面填一个数或表达式。"""

print("一个批次有 3 对句子，分别选中 2、4、3 个词。遮词交叉熵总和应除以多少？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == sum([2,4,3]):
    print("核对通过。MLM 按被选中的词元数平均，NSP 按句对数平均。")
else:
    print("只数所有选中位置，句对数留给另一个分类头。")
