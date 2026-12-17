"""13.13 实战Kaggle比赛：图像分类（CIFAR-10）。先观察结果，在下面填一个数或表达式。"""

print("10 个类别，每类留 15 张验证。1000 张标注图还剩多少张训练？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer + 10*15 == 1000:
    print("核对通过。先固定验证集，再在相同划分上比较方案。")
else:
    print("先数出留作验证的总数。")
