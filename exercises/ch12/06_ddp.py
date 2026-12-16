"""12.6 多GPU的简洁实现。读图后，填一个数或表达式即可。"""

print("4 个进程在本步共处理 16 条，DDP 默认平均。反传前，局部损失和要乘几？")
scale = None  # TODO 只改这一处

if scale is None:
    print("先想一想，再把 scale 右边的 None 换成你的答案。")
elif scale / 4 == 1 / 16:
    print("核对通过。同样的系数也会乘到梯度上，最后就恢复了整批平均。")
else:
    print("框架会再除以进程数，需要让最终系数等于总条数的倒数。")
