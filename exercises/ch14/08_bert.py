"""14.8 来自Transformers的双向编码器表示（BERT）。先观察结果，在下面填一个数或表达式。"""

print("两句话里的 bank 在同一位置，用相同的静态词表查它。仅这一步得到几个不同的词向量？")
answer = None  # TODO 只改这一处

if answer is None:
    print("把 None 换成你的预测，保存后再运行。")
elif answer == len(set(['bank','bank'])):
    print("核对通过。同一个编号查同一行，后续的上下文计算才能把它们分开。")
else:
    print("暂时停在注意力之前，两次查的是哪一行？")
