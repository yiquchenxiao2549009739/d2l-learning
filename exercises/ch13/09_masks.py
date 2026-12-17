"""13.9 语义分割和数据集。先观察结果，在下面填一个数或表达式。"""

print("实例图的一行是 [0,2,2,0,3]，合并为行人语义后，有几个前景像素？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == sum(v > 0 for v in [0,2,2,0,3]):
    print("核对通过。前景面积由像素数决定，与实例编号大小无关。")
else:
    print("每个正数所在的位置都要数一次。")
