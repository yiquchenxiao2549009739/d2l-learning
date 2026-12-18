"""16.5 为本书做贡献。看图后，在下面填一个数或表达式。"""

print("先把斜率 4 暂存，再把工作区斜率改成 7。没有再次暂存就执行普通 git commit。新提交对输入 5 的预测是多少？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 4 * 5:
    print("核对通过。工作区后来改成的 7 仍在这次提交之外。")
else:
    print("只看上一次 git add 保存的内容。")
