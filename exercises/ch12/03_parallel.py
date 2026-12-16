"""12.3 自动并行。读图后，填一个数或表达式即可。"""

print("两项独立任务同时开始，GPU 用 4 毫秒，CPU 用 9 毫秒。最早何时全部完成？")
elapsed_ms = None  # TODO 只改这一处

if elapsed_ms is None:
    print("先想一想，再把 elapsed_ms 右边的 None 换成你的答案。")
elif elapsed_ms >= 4 and elapsed_ms >= 9 and elapsed_ms in (4, 9):
    print("核对通过。重叠部分只算一次，最后一项结束时才能交付。")
else:
    print("画两条从 0 出发的线，观察哪个终点靠右。")
