"""12.7 参数服务器。读图后，填一个数或表达式即可。"""

print("3 个节点做环形求和及分发，两阶段合计几轮？")
rounds = None  # TODO 只改这一处

if rounds is None:
    print("先想一想，再把 rounds 右边的 None 换成你的答案。")
elif rounds / 2 == 3 - 1:
    print("核对通过。每轮前进一跳。先归约，再分发。")
else:
    print("一份结果需要先沿环走过其余节点，再送到其他人手中。")
