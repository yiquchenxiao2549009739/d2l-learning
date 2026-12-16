"""12.2 异步计算。读图后，填一个数或表达式即可。"""

print("调用在第 3 毫秒返回，确认完成在第 11 毫秒。返回之后还等几毫秒？")
waiting_ms = None  # TODO 只改这一处

if waiting_ms is None:
    print("先想一想，再把 waiting_ms 右边的 None 换成你的答案。")
elif 3 + waiting_ms == 11:
    print("核对通过。返回前的时间加上等待时间才是全程。")
else:
    print("在同一根轴上标出两个时刻，求它们的间隔。")
