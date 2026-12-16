"""12.7 在内存里逐轮传递梯度分块，对照参数服务器与环形求和。"""
from lab import arguments, show
import torch


def server(parts):
    # 每个 key 是一列。所有人 push 完再 pull，读取同一轮的和。
    store = {}
    for worker in parts:
        for key, value in enumerate(worker.tolist()):
            store[key] = store.get(key, 0) + value
    return torch.tensor([store[key] for key in range(len(store))], dtype=parts.dtype)


def ring(parts):
    # 第一步每人把自己的同号块传给右邻，下一轮转发刚收到的块。
    n = len(parts)
    state = parts.clone()
    rounds = [state[:, 0].tolist()]
    for phase in ("reduce", "gather"):
        for step in range(n-1):
            before = state.clone()  # 所有人读上轮快照，不能在同一轮连传两跳
            for rank in range(n):
                key = (rank - step + int(phase == "gather")) % n
                right = (rank + 1) % n
                if phase == "reduce":
                    state[right, key] += before[rank, key]
                else:
                    state[right, key] = before[rank, key]
            rounds.append(state[:, 0].tolist())
    return state, rounds


def experiment(workers):
    # 每四条标签 [1,1,1,5]。两人各两条，四人各一条，八人重复一批。
    y = torch.tensor([1, 1, 1, 5] * max(1, workers // 4), dtype=torch.float64)
    local_sums = -y.view(workers, -1).sum(dim=1)
    # 首列是 w=0 的梯度和，其余列取不同倍数，用来检查分块传递。
    parts = local_sums[:, None] * torch.arange(1, workers + 1)
    total = server(parts)
    received, rounds = ring(parts)
    assert torch.equal(total, parts.sum(0))
    assert torch.equal(received, total.expand_as(parts))
    gradient = total[0].item() / len(y)
    assert gradient == -2
    size = 32  # 通信量另按 32 MiB 的完整梯度估算，不用小张量冒充网络实测
    return dict(workers=workers, examples=len(y), parts=parts.tolist(),
                sum=total.tolist(), first_key_trace=rounds, gradient=gradient,
                model_mib=size, server_send_mib=workers*size,
                ring_send_mib=2*(workers-1)*size/workers, rounds=2*(workers-1))


if __name__ == "__main__":
    args = arguments(__doc__, "workers", 4, (2, 4, 8), "参与环同步的工作节点数")
    if args.guided:
        print("没有中心服务器，大家怎样都拿到同一份梯度和？")
    d = experiment(args.workers)
    for i, values in enumerate(d["first_key_trace"]):
        print(f"第 {i} 轮，第 0 块", values)
    show(7, args, d, f"同步后的平均梯度 {d['gradient']}。按 32 MiB 估算，"
         f"中心下发 {d['server_send_mib']} MiB，环中每人发送 {d['ring_send_mib']} MiB。")
