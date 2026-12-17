"""13.4 锚框。先观察结果，在下面填一个数或表达式。"""

print("同类两个框 IoU 为 0.65，分数不同。NMS 门槛为 0.70，最后留下几个？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 2 - int(0.65 > 0.70):
    print("核对通过。重叠没有超过门槛，两框都留下。")
else:
    print("比较的是两框的 IoU 和门槛。")
