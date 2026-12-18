"""16.1 用一个新 Jupyter 内核执行配套笔记本，比较是否重算依赖项。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE, LOCAL
from pathlib import Path
import json
import os
import sys
import nbformat
from nbclient import NotebookClient


def execute(refresh):
    path = Path(__file__).with_suffix(".ipynb")
    book = nbformat.read(path, as_version=4)
    if not refresh:
        book.cells = [cell for cell in book.cells if cell.id!="refresh"]
    nbformat.validate(book)
    # 在项目缓存中写内核说明，保证使用启动本脚本的解释器。
    root = Path(os.environ["JUPYTER_DATA_DIR"])/"kernels"/"appendix16"
    root.mkdir(parents=True,exist_ok=True)
    spec = dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                display_name="Appendix 16",language="python")
    (root/"kernel.json").write_bytes(json.dumps(spec).encode("utf8"))
    client = NotebookClient(book,kernel_name="appendix16",timeout=120,record_timing=False)
    client.execute(cwd=str(path.parent))
    LOCAL.mkdir(parents=True,exist_ok=True)
    nbformat.write(book,LOCAL/"01_last_run.ipynb")
    cells = {c.id:c for c in book.cells if c.cell_type=="code"}
    def numbers(key):
        log = "".join(o.text for o in cells[key].outputs if o.output_type=="stream" and o.name=="stdout")
        return [float(v) for v in log.strip().splitlines()[-1].split()]
    return numbers("change"), numbers("read"), numbers("benchmark"), {k:v.execution_count for k,v in cells.items()}


def experiment(refresh, device):
    before, after, ms, order = execute(refresh)
    assert before == [4,6] and after == [4,12 if refresh else 6]
    fig, (ax,) = panels("Notebook   /   变量更新后，哪些值还停在上一次？", columns=1)
    fig.subplots_adjust(left=.115,right=.94,top=.76,bottom=.245)
    vals = [6, before[1], after[1]]
    bars = ax.bar(range(3), vals, width=.54, color=[BLUE,ORANGE,GREEN if refresh else ORANGE])
    ax.set(xticks=range(3),xticklabels=["斜率为 2","只改为 4","重算列表" if refresh else "跳过重算"],
           ylabel="列表中最后一个数",ylim=(0,15))
    ax.axhline(12,color="#5d7985",ls="--",lw=1.5)
    ax.bar_label(bars,fmt="%.0f",padding=4,fontsize=14)
    ax.set_title("输入 x 为 3，虚线代表新斜率对应的 4 × 3",fontsize=13,pad=11)
    foot(fig, f"在新内核中执行 {len(order)} 个代码格    ·    列表末项为 {after[1]:.0f}")
    data = dict(before=before,after=after,execution=order,cpu_median_ms=dict(AB=ms[0],ATB=ms[1]))
    return fig,data,(f"当前斜率 4，列表末项 {after[1]:.0f}。CPU 矩阵乘法 AB 与 A 转置乘 B "
                     f"中位耗时 {ms[0]:.3f}、{ms[1]:.3f} 毫秒。")


if __name__=="__main__":
    if sys.platform == "win32":
        # 在 Windows 上为 Jupyter 消息通道提供 add_reader。
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    run(1,"斜率从 2 改为 4，列表里的 6 会自己变成 12 吗？",
        "refresh",[1,0],experiment,"是否重新运行生成列表的单元格")
