"""14.6 子词嵌入。先观察结果，在下面填一个数或表达式。"""

print("只考虑 BPE 当前序列 [p, l, a, y]。应用一次把 p 和 l 合并为 pl 的规则后，还有几段？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == len(['pl','a','y']):
    print("核对通过。每成功合并一对，当前序列长度就减少 1。")
else:
    print("两个相邻项变成一个，其他项保持。")
