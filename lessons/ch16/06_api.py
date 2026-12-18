"""16.6 读取本机 d2l.torch 的签名，用一次训练核对梯度的平均方式。"""
from lab import run, panels, foot, GREEN, ORANGE, BLUE
from importlib.metadata import version
import inspect
import torch


def experiment(mean, device):
    from d2l import torch as d2l
    names = ["load_array","linreg","squared_loss","sgd","try_gpu","Timer","BERTModel"]
    signatures = {name:str(inspect.signature(getattr(d2l,name))) for name in names}
    x = torch.arange(1,6,dtype=torch.float64).reshape(-1,1)
    y = 4*x
    batches = d2l.load_array((x,y),batch_size=3,is_train=False)
    w = torch.zeros((1,1),dtype=torch.float64,requires_grad=True)
    ref = torch.zeros_like(w,requires_grad=True)
    opt = torch.optim.SGD([ref],lr=.04)
    steps = []
    for _ in range(4):
        for X,Y in batches:
            terms = d2l.squared_loss(d2l.linreg(X,w,0),Y)
            (terms.mean() if mean else terms.sum()).backward()
            gradient = float(w.grad)
            d2l.sgd([w],.04,len(X))
            assert float(w.grad)==0.
            opt.zero_grad()
            ((X@ref-Y).square().mean()/2).backward()
            opt.step()
            steps.append(dict(batch=len(X),gradient=gradient,w=float(w.detach()),ref=float(ref.detach())))
    error = max(abs(s["w"]-s["ref"]) for s in steps)
    assert (error<1e-12)==(not mean)
    fig,(ax,) = panels("d2l.sgd   /   同一个批次，梯度到底平均了几次？",columns=1)
    fig.subplots_adjust(left=.105,right=.945,top=.765,bottom=.245)
    ax.axhline(4,color=BLUE,ls=":",lw=1.5,label="目标斜率 4")
    ax.plot([0]+[s["ref"] for s in steps],"o-",lw=2.5,color=GREEN,label="PyTorch 批内均值")
    method = "先取均值" if mean else "先求和"
    ax.plot([0]+[s["w"] for s in steps],"x--",ms=8,mew=2,color=ORANGE,label=f"d2l {method}")
    ax.set(xticks=range(9),ylim=(-.25,5.45),ylabel="斜率",xlabel="更新步数")
    ax.legend(loc="upper center",ncol=3,fontsize=10)
    ax.set_title("每轮 5 条样本，分为 3 条和 2 条两批",fontsize=12,pad=10)
    foot(fig,f"d2l {version('d2l')}    ·    第 1 步斜率 {steps[0]['w']:.4f}    ·    第 8 步斜率 {steps[-1]['w']:.4f}")
    result = dict(version=version("d2l"),signatures=signatures,steps=steps,max_error=error)
    return fig,result,(f"d2l {result['version']} 的 sgd{signatures['sgd']}，"
                       f"首批反传梯度 {steps[0]['gradient']:.4f}，与参照最大参数差 {error:.6g}。")


if __name__=="__main__":
    run(6,"d2l.sgd 已经除过批量大小，反传前还要取均值吗？","mean",[0,1],experiment,"反向传播前是否先取平均")
