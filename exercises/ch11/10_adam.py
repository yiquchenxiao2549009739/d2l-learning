"""11.10 从原始矩到有限步偏差校正。"""
import torch


def main():
    g1,g2 = torch.tensor([2., -.5],dtype=torch.float64),torch.tensor([-1.,.25],dtype=torch.float64)
    beta1,beta2,eta,eps=.9,.99,.03,1e-8

    m1 = None  # TODO 1：由零历史得到第一步一阶矩。
    if m1 is None:
        print('先完成 TODO 1。由零历史得到第一步一阶矩。')
        return

    v1 = None  # TODO 2：由零历史得到第一步二阶矩。
    if v1 is None:
        print('先完成 TODO 2。由零历史得到第一步二阶矩。')
        return

    m2 = None  # TODO 3：计算第二步的一阶矩。
    if m2 is None:
        print('先完成 TODO 3。计算第二步的一阶矩。')
        return

    v2 = None  # TODO 4：计算第二步的二阶矩。
    if v2 is None:
        print('先完成 TODO 4。计算第二步的二阶矩。')
        return

    corrected_m = None  # TODO 5：用步数 2 校正梯度均值。
    if corrected_m is None:
        print('先完成 TODO 5。用步数 2 校正梯度均值。')
        return

    corrected_v = None  # TODO 6：用步数 2 校正梯度平方。
    if corrected_v is None:
        print('先完成 TODO 6。用步数 2 校正梯度平方。')
        return

    step = None  # TODO 7：用校正值求第二步增量。
    if step is None:
        print('先完成 TODO 7。用校正值求第二步增量。')
        return

    yogi = None  # TODO 8：从同一个 v1 出发按 Yogi 规则改二阶矩。
    if yogi is None:
        print('先完成 TODO 8。从同一个 v1 出发按 Yogi 规则改二阶矩。')
        return

    assert step.shape==g1.shape and bool((corrected_v>0).all())
    assert not torch.allclose(yogi,v2)
    print('Adam 增量',step.tolist(),'Yogi 二阶',yogi.tolist())


if __name__ == '__main__':
    main()
