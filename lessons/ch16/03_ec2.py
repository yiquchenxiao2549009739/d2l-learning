"""16.3 在本地模拟云主机中断。把真实的训练状态交给另一个进程继续。"""
from lab import run, panels, foot, GREEN, ORANGE, BLUE, LOCAL
from resume import initialize, train
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import torch


def experiment(optimizer, device):
    model,opt = initialize()
    first = train(model,opt,4)
    velocity = opt.state[model.weight]["momentum_buffer"].item()
    LOCAL.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=LOCAL) as temp:
        path = Path(temp)/"step4.pt"
        torch.save({"model":model.state_dict(), "optimizer":opt.state_dict(), "step":4},path)
        baseline = first + train(model,opt,8)
        worker = Path(__file__).with_name("resume.py")
        output = subprocess.check_output([sys.executable, str(worker), str(path), str(optimizer)])
        restored = first + json.loads(output)
    delta = [abs(x-y) for x,y in zip(baseline,restored)]
    assert len(restored)==12 and (max(delta)<1e-12)==bool(optimizer)
    fig,(ax,) = panels("中断后续训   /   恢复到第 4 步，再走 8 步", columns=1)
    fig.subplots_adjust(left=.10,right=.95,top=.77,bottom=.23)
    x = list(range(13))
    ax.axhline(4,ls=":", color=BLUE, lw=1.5,label="目标斜率 4")
    ax.axvline(4,ls="--",color="#889da7")
    ax.plot(x,[0]+baseline,"o-",color=GREEN,lw=2.6,ms=6,label="连续训练")
    ax.plot(x[4:],restored[3:],"x--",color=ORANGE,lw=2,ms=8,mew=2,
            label="恢复权重和动量" if optimizer else "仅恢复权重")
    ax.set(xticks=x,xlabel="更新步数",ylabel="斜率",ylim=(-.25,7.9))
    ax.legend(loc="upper center",ncol=3,fontsize=10)
    ax.set_title("竖线之后的橙色轨迹来自新进程",fontsize=12,pad=10)
    foot(fig,f"本地 CPU 实验    ·    续训与连续训练的最大绝对差 {max(delta):.5f}")
    data = dict(cut=4,velocity=velocity,baseline=baseline,restored=restored,delta=delta)
    return fig,data,f"第 5 步连续训练 {baseline[4]:.5f}，续训 {restored[4]:.5f}，最大差 {max(delta):.5f}。"


if __name__=="__main__":
    run(3,"换到新进程续训，只保存模型权重够吗？","optimizer",[1,0],experiment,"是否同时恢复动量状态")
