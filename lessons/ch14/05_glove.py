"""14.5 用手设的共现表拟合 GloVe 目标，观察次数取对数后的变化。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE
import torch


def experiment(count, device):
    rows = ["ice", "steam", "cloth"]
    cols = ["solid", "gas", "water", "wear"]
    x = torch.tensor([[count, 1., 4., 0.], [1., 8., 4., 0.], [1., 1., 2., 8.]])
    i, j = torch.where(x > 0)
    target = x[i, j].log()
    weight = (x[i, j] / 8).clamp(max=1).pow(.75)
    # 中心表、上下文表和两组偏置各自独立。
    v = torch.nn.Parameter(torch.randn(3, 3)*.1)
    u = torch.nn.Parameter(torch.randn(4, 3)*.1)
    b = torch.nn.Parameter(torch.zeros(3))
    c = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.Adam([v, u, b, c], lr=.04)
    curve = []
    for step in range(301):
        pred = (v[i] * u[j]).sum(1) + b[i] + c[j]
        loss = (weight * (pred - target).square()).mean()
        if step % 20 == 0:
            curve.append(float(loss.detach()))
        if step == 300:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    ratio = (x[0,0]/x[0].sum())/(x[1,0]/x[1].sum())
    fit = (v @ u.T + b[:, None] + c[None, :]).detach()
    err = float((pred.detach()-target).abs().max())
    fig, (a,bx) = panels("共现次数   /   先统计，再拟合对数", gap=.43)
    fig.subplots_adjust(left=.112, right=.956, top=.735, bottom=.245)
    a.imshow(x, cmap="GnBu", vmin=0, vmax=9, aspect="auto")
    a.set(yticks=range(3), yticklabels=rows, xticks=range(4), xticklabels=cols)
    a.tick_params(axis="x", labelsize=10)
    for r in range(3):
        for k in range(4):
            a.text(k,r,str(int(x[r,k])),va="center",ha="center",color="white" if x[r,k]>5 else "#153649")
    a.set_title("手设的共现表", fontsize=13, pad=13)
    bx.plot(range(3), target[:3].tolist(), "o", markersize=14, color=ORANGE, label="目标 ln X")
    bx.plot(range(3), fit[0,:3].tolist(), "x", ms=9, mew=2, color="#092f46", label="拟合结果")
    bx.set(xticks=range(3), xticklabels=cols[:3], ylim=(-.22,2.8), xlim=(-.28,2.28))
    bx.set_title("ice 这一行的三个非零格", fontsize=13, pad=13)
    bx.legend(loc="upper center", ncol=2, fontsize=9, columnspacing=.4, handletextpad=.2)
    bx.grid(axis="y", alpha=.23)
    foot(fig, f"ice 与 solid 共现 {count} 次    ·    目标 {target[0]:.3f}    ·    300 步后拟合值 {fit[0,0]:.3f}")
    return fig, dict(counts=x.tolist(), observed=len(i), log_target=target.tolist(), fit=fit[i,j].tolist(),
                     max_error=err, conditional_ratio=float(ratio), loss_20_steps=curve), (
        f"拟合 {len(i)} 个非零格。ln({count})={target[0]:.3f}，solid 的条件概率比为 {ratio:.3f}。")


if __name__ == "__main__":
    run(5, "出现八次和两次，拟合目标相差多少？", "count", [8, 2], experiment, "ice 和 solid 的共现次数")
