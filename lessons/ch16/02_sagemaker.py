"""16.2 在本地演算 Notebook 实例的空闲成本。数值为假设，未调用 AWS。"""
from lab import run, panels, foot, GREEN, ORANGE, BLUE


def estimate(idle):
    # 费率用百分之一计费单位表示。每小时 3.60，磁盘每小时另算 0.01。
    compute_minutes = 30 + idle
    compute = 360 * compute_minutes // 60
    storage = 24 * 1
    return dict(idle=idle, minutes=compute_minutes, compute=compute/100,
                storage=storage/100, total=(compute+storage)/100)


def experiment(idle, device):
    grid = [estimate(i) for i in range(0,121,5)]
    selected = estimate(idle)
    assert round(selected["total"]-grid[0]["total"],2)==round(idle*.06,2)
    fig,(a,b) = panels("托管笔记本   /   关闭网页后，实例何时停止？",gap=.4)
    fig.subplots_adjust(left=.11,right=.95,bottom=.24,top=.74)
    a.barh(["实例"],[30],color=GREEN,height=.35)
    if idle:
        a.barh(["实例"],[idle],left=[30],color=ORANGE,height=.35)
    a.axvline(30,ls="--",color=BLUE)
    a.text(30,.36,"关网页",ha="center",fontsize=11,color=BLUE)
    a.text(30+idle,-.37,"停止",ha="center",fontsize=11,color=GREEN)
    a.set(xlim=(0,155),ylim=(-.65,.65),yticks=[],xticks=[0,30,60,90,120,150],xlabel="已运行分钟")
    a.set_title("绿色为工作，橙色为空闲",fontsize=12,pad=12)
    vals = [selected[t] for t in ("compute","storage","total")]
    bars = b.bar(["计算","存储","合计"],vals,color=[BLUE,ORANGE,GREEN],width=.6)
    b.bar_label(bars,fmt="%.2f",padding=4)
    b.set(ylim=(0,10.8),ylabel="假设计费单位",xlabel="磁盘保留 24 小时")
    b.set_title("本地估算，不代表实际报价",fontsize=12,pad=12)
    foot(fig, f"每小时按 3.60 估算计算费    ·    空闲 {idle} 分钟，多花 {idle*.06:.2f} 个单位")
    return fig,dict(scenarios=grid,selected=selected,work=30,hours=24,rate=3.6,disk_rate=.01),(
        f"本地算例，计算 {selected['compute']:.2f}，存储 0.24，共 {selected['total']:.2f} 个单位。未访问云服务。")


if __name__=="__main__":
    run(2,"关掉笔记本网页后继续空闲一小时，会多算多少费用？",
        "idle",[60,0,15,30,45,90,120],experiment,"工作结束到停止实例之间的分钟数")
