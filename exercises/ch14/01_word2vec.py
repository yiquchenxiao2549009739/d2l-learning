"""14.1 词嵌入（word2vec）。先观察结果，在下面填一个数或表达式。"""

print("中心词左边有 2 个邻居、右边有 1 个。跳元模型会产生几个有方向的正词对？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 2 + 1:
    print("核对通过。邻居逐个提供目标，中心词本身不再配一次。")
else:
    print("每个真实邻居和中心词配一次。")
