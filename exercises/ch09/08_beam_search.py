"""9.8 练习：维护带累计对数分的候选并检查长度排序。"""
from math import exp, log, isclose


def main():
    table = {(): [('A', .65), ('B', .35)], ('A',): [('EOS', .5), ('X', .5)],
             ('B',): [('EOS', .98), ('X', .02)]}
    paths = {}
    for width in (1, 2):
        beam = [((), 0.)]
        for _ in range(2):
            expanded = []
            for prefix, log_probability in beam:
                ended = None  # TODO 1：判断非空前缀是否已经结束。
                if ended is None:
                    print('完成 TODO 1，结束后停止扩展。')
                    return
                if ended:
                    expanded.append((prefix, log_probability))
                    continue
                choices = None  # TODO 2：根据前缀读取下一词的条件概率。
                if choices is None:
                    return
                for token, probability in choices:
                    next_prefix = None  # TODO 3：追加当前候选词。
                    score = None  # TODO 4：合并累计分与当前对数概率。
                    if next_prefix is None or score is None:
                        print('完成 TODO 3–4，为整条新候选打分。')
                        return
                    expanded.append((next_prefix, score))
            kept = None  # TODO 5：全局降序排列，并截取 width 条。
            if kept is None:
                return
            beam = kept
        complete = None  # TODO 6：保留以 EOS 结束的路径。
        if complete is None:
            return
        words, score = (complete or beam)[0]
        prob = None  # TODO 7：把对数分转回累计概率。
        if prob is None:
            return
        paths[width] = (words, prob)

    normalized = None  # TODO 8：以长度的 0.75 次方归一化宽 2 的对数概率。
    if normalized is None:
        print('完成 TODO 8，长度用含 EOS 的输出词元数。')
        return
    assert paths[1][0] == ('A','EOS') and isclose(paths[1][1],.325)
    assert paths[2][0] == ('B','EOS') and isclose(paths[2][1],.343)
    assert isclose(normalized, log(.343)/(2**.75))
    print(paths, '宽 2 归一化分', normalized)


if __name__ == '__main__':
    main()
