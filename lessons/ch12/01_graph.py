"""12.1 同一份损失函数，逐句执行和先记录运算关系会不会得到不同结果？"""
from lab import arguments, show
import torch
from torch.fx import symbolic_trace


def loss(x, w, y):
    prediction = x * w
    residual = prediction - y
    return residual.square().mean() / 2


def experiment(last):
    x = torch.ones(4, dtype=torch.float64)
    y = torch.tensor([1., 1., 1., last], dtype=x.dtype)
    graph = symbolic_trace(loss)
    weights = torch.linspace(-1, 5, steps=49, dtype=x.dtype)
    direct = torch.stack([loss(x, w, y) for w in weights])
    replay = torch.stack([graph(x, w, y) for w in weights])
    torch.testing.assert_close(direct, replay, rtol=0, atol=0)
    w = torch.tensor(0., dtype=x.dtype, requires_grad=True)
    value = graph(x, w, y)
    value.backward()
    direct_grad = torch.autograd.grad(loss(x, w, y), w)[0]
    assert w.grad.item() == direct_grad.item() == -y.mean().item()
    print(graph.code)
    return dict(targets=y.tolist(), weights=weights.tolist(), eager=direct.tolist(),
                fx=replay.tolist(), graph=graph.code, start=value.item(),
                gradient=w.grad.item(), optimum=y.mean().item(),
                max_error=(direct-replay).abs().max().item())


if __name__ == "__main__":
    args = arguments(__doc__, "last", 5, (1, 5, 9), "最后一条样本的目标值")
    if args.guided:
        print("先猜一猜，四条样本共用同一个预测值时，损失最低点在哪里？")
    d = experiment(args.last)
    show(1, args, d, f"w=0 时损失 {d['start']}，梯度 {d['gradient']}。"
         f"两种写法最大差 {d['max_error']}，最低点在 w={d['optimum']}。")
