"""12.1 编译器和解释器。读图后，填一个数或表达式即可。"""

print("若四条目标都为 1，让全部误差归零的共同预测值是多少？")
prediction = None  # TODO 只改这一处

if prediction is None:
    print("先想一想，再把 prediction 右边的 None 换成你的答案。")
elif all((prediction - y) ** 2 == 0 for y in [1, 1, 1, 1]):
    print("核对通过。共同预测值等于每条目标时，逐条损失都为零。")
else:
    print("让预测减去每条目标后都等于零。")
