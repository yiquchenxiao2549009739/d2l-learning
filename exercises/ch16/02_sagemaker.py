"""16.2 使用Amazon SageMaker。看图后，在下面填一个数或表达式。"""

print("按本例费率，工作结束后又空闲 45 分钟才停机。仅这段空闲增加多少个计费单位？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif abs(answer - 3.60 * 45 / 60) < 1e-8:
    print("核对通过。比较两种方案时，两边相同的磁盘费用抵消了。")
else:
    print("只用空闲小时数乘计算费率，磁盘保留时间没有变。")
