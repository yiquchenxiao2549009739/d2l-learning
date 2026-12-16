"""12.4 硬件。读图后，填一个数或表达式即可。"""

print("32 条样本作为一批共用 160 微秒，平均每条分摊几微秒？")
per_item_us = None  # TODO 只改这一处

if per_item_us is None:
    print("先想一想，再把 per_item_us 右边的 None 换成你的答案。")
elif per_item_us * 32 == 160:
    print("核对通过。每条的平均开销能描述吞吐量，单次请求仍可能要等整批结束。")
else:
    print("从每条的平均时间乘回样本数，应得到整批时间。")
