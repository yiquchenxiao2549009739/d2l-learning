"""16.4 对同一个小网络实测训练吞吐、每步耗时和 GPU 峰值张量显存。"""
from lab import run, panels, foot, GREEN, ORANGE, BLUE
from statistics import median
from time import perf_counter
import copy
import torch
from torch import nn


def synchronize(device):
    if device=="cuda":
        torch.cuda.synchronize()


def measure(template, data, batch, device):
    model = copy.deepcopy(template).to(device)
    x = data[:batch].clone().to(device)
    y = 4*x[:,:1]
    opt = torch.optim.SGD(model.parameters(), lr=.0002)
    def step():
        opt.zero_grad(set_to_none=True)
        loss = (model(x)-y).square().mean()
        loss.backward()
        opt.step()
        return loss.detach()
    for _ in range(4):
        step()
    synchronize(device)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    readings = []
    for _ in range(7):
        synchronize(device)
        start = perf_counter()
        for _ in range(8):
            loss = step()
        synchronize(device)
        readings.append((perf_counter()-start)*1000/8)
    ms = median(readings)
    peak = torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None
    assert torch.isfinite(loss) and ms>0
    return dict(batch=batch,groups_ms=readings,ms=ms,rate=batch*1000/ms,
                peak_mib=peak,final_loss=float(loss))


def experiment(batch, device):
    # 固定数据、起点和每步的工作内容，不含从磁盘读取或首次复制到显卡的时间。
    sizes = [16,32,64,128,256,512]
    template = nn.Sequential(nn.Linear(1024,512),nn.ReLU(),nn.Linear(512,1))
    data = torch.randn(max(sizes),1024)
    devices = ["cpu","cuda"] if device=="cuda" else ["cpu"]
    records = {dev:[measure(template,data,b,dev) for b in sizes] for dev in devices}
    idx = sizes.index(batch)
    chosen = records[device][idx]
    fig,(a,b) = panels("选硬件   /   同一个训练步，改变批量",gap=.41)
    fig.subplots_adjust(left=.115,right=.95,top=.765,bottom=.24)
    for ax in (a,b):
        ax.axvline(idx,color=ORANGE,lw=1.5,ls="--")
        ax.set_xticks(range(len(sizes)),sizes,fontsize=10)
        ax.set_xlabel("每批样本数")
        ax.grid(axis="y",alpha=.22)
    for dev,rows in records.items():
        a.plot([r["rate"]/1000 for r in rows],"o-",color=GREEN if dev=="cuda" else BLUE,
               label="GPU" if dev=="cuda" else "CPU", lw=2)
    a.set_title("吞吐量（千条 / 秒）",fontsize=12,pad=11)
    a.legend(fontsize=10)
    a.set_ylim(bottom=0)
    if device=="cuda":
        b.plot([r["peak_mib"] for r in records[device]],"s-",lw=2,color=GREEN)
        b.set_title("峰值张量显存（MiB）",fontsize=12,pad=11)
    else:
        b.plot([r["ms"] for r in records[device]],"s-",lw=2,color=BLUE)
        b.set_title("CPU 每步毫秒数",fontsize=12,pad=11)
    b.set_ylim(bottom=0)
    label = "GPU" if device=="cuda" else "CPU"
    foot(fig, f"橙线选中批量 {batch}    ·    {label} 每步 {chosen['ms']:.3f} 毫秒    ·    {chosen['rate']:,.0f} 条 / 秒")
    gpu = torch.cuda.get_device_name(0) if device=="cuda" else None
    stats = dict(records=records,selected=batch,threads=torch.get_num_threads(),gpu=gpu,
                 parameters=sum(p.numel() for p in template.parameters()))
    return fig,stats,f"批量 {batch}，{label} 每步 {chosen['ms']:.3f} 毫秒，每秒 {chosen['rate']:.0f} 条。"


if __name__=="__main__":
    run(4,"每一步更慢，为什么每秒还能处理更多样本？",
        "batch",[256,32,16,64,128,512],experiment,"在六档实测结果中突出哪一档")
