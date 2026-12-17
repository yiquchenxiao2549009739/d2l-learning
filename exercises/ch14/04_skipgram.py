"""14.4 预训练word2vec。先观察结果，在下面填一个数或表达式。"""

print("模型甲训练损失 0.20、验证 0.60，乙训练 0.30、验证 0.45。若按相同验证集的损失选择，甲填 1，乙填 2。")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == 2:
    print("核对通过。用未参与梯度更新的样本比较候选模型。")
else:
    print("只比较两次验证的同一项指标。")
