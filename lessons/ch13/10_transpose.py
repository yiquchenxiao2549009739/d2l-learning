"""13.10 把每个输入值乘上小核，再把它放回输出平面。"""
from lab import run, panels, foot, INK
import torch
from torch.nn.functional import conv_transpose2d, conv2d


def scatter(x, kernel, stride):
    width = (len(x) - 1) * stride + len(kernel)
    out = torch.zeros(width, width)
    for i in range(2):
        for j in range(2):
            r, c = i * stride, j * stride
            out[r:r+2, c:c+2] += x[i,j] * kernel
    return out


def experiment(stride, device):
    x = torch.tensor([[0., 1.], [2., 3.]])
    k = x.clone()
    y = scatter(x, k, stride)
    actual = conv_transpose2d(x[None,None], k[None,None], stride=stride)[0,0]
    torch.testing.assert_close(y, actual)
    # 内积相等说明它实现了转置作用。把结果卷回去一般不会还原输入。
    v = torch.arange(y.numel()).reshape(y.shape).float()
    def forward(z):
        return conv2d(z[None,None], k[None,None], stride=stride)[0,0]
    assert (forward(v) * x).sum() == (v * y).sum()
    assert not torch.equal(forward(y), x)
    fig, axes = panels(f"转置卷积   /   步幅 {stride} 时，贡献落在哪里？", columns=3, gap=.2)
    for ax, matrix, label in zip(axes,[x,k,y],["输入","卷积核",f"累加结果   {len(y)} × {len(y)}"]):
        ax.imshow(matrix, cmap="GnBu", vmin=0, vmax=max(1,matrix.max().item()))
        ax.set_title(label)
        ax.axis("off")
        for i, row in enumerate(matrix):
            for j, val in enumerate(row):
                ax.text(j,i,f"{val:g}", ha="center",va="center",fontsize=16,
                        color="white" if val>matrix.max()*.65 else INK)
    foot(fig, "步幅 1 让相邻的 2 × 2 区域重叠    ·    步幅 2 让它们并排放置")
    return fig, dict(output=y.tolist(), adjoint_inner=float((v*y).sum()), back=forward(y).tolist()), f"逐格累加与 PyTorch 一致，输出为 {y.tolist()}。"


if __name__ == "__main__":
    run(10, "把步幅从 1 改成 2，哪些格子不再重叠？", "stride", [1,2], experiment, "核的移动步幅")
