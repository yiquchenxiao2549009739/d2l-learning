"""13.7 单发多框检测（SSD）。先观察结果，在下面填一个数或表达式。"""

print("本例每个候选输出 5 个数。若有 100 个候选，一张图总计输出几个数？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 100 * (1+4):
    print("核对通过。一个前景分数和四个位置偏移对应一行。")
else:
    print("把候选数和每行宽度相乘。")
