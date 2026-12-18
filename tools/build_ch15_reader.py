"""从第 15 章讲义生成离线读图页使用的文本，不重跑实验。"""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/ch15"
LABELS = ["影评数据","双向 LSTM","文本卷积","句对关系","词语对齐","BERT 输出","BERT 微调"]

def section(n, path):
    doc = path.read_text(encoding="utf8")
    name = doc.splitlines()[0].split(" ",2)[-1]
    first, second, third = doc.split("<!-- pagebreak -->")
    intro = first.split("## 01 ")[1].split("### ")[0].strip().split("\n\n")
    table, example = first.split("<!-- side -->")
    caption, cells = table.split("### ")[1].strip().split("\n\n")
    rows = [[cell.strip() for cell in line.strip("|").split("|")]
            for i, line in enumerate(cells.splitlines()) if i != 1]
    title, worked, tip = example.split("### ")[1].strip().split("\n\n")
    body, sidebar = second.split("<!-- side -->")
    left, right = third.split("<!-- side -->")
    messages = sidebar.split("```")[-1].strip().replace("`","").split("\n\n")
    commands = re.findall(r"```powershell\n(.+?)\n```", left, re.S)
    labels, readings = [], []
    for tag in ["","_compare"]:
        stem = "15_"+str(n)+tag
        metrics = json.loads((OUT / (stem+"_metrics.json")).read_text(encoding="utf8"))
        key, value = next(iter(metrics["option"].items()))
        readings.append(metrics)
        labels.append(f"{key} = {value}")
        assert (OUT/"figures"/(stem+".png")).exists()
    return dict(name=name, short=LABELS[n-1], question=intro[0], intro=intro[1],
                caption=caption, rows=rows, title=title, worked=worked, tip=tip,
                principle=intro[2], slug=path.stem, options=labels,
                readings=readings, code=sidebar.split("```python\n")[1].split("\n```")[0], explain=messages,
                guide=body.strip().split("\n\n")[-1], change=left.split("## 03 ")[1].splitlines()[0],
                contrast=re.search(r"!\[(.+?)\]\(",right).group(1),
                exercise=left.split("### 随堂练习")[1].strip().split("\n\n")[0],
                expected=left.split("```powershell")[1].split("```")[1].strip().split("\n\n")[0],
                commands=commands, transition=right.strip().split("\n\n")[-2])


def main():
    docs = sorted((ROOT / "docs/ch15").glob("[0-9][0-9]_*.md"))
    assert len(docs) == len(LABELS)
    pages = [section(i,p) for i,p in enumerate(docs,1)]
    text = "const chapters = " + json.dumps(pages, ensure_ascii=False, indent=2) + "\n"
    (OUT/"pages.js").write_bytes(text.encode("utf8"))
    print("已生成 7 节离线看图内容。")


if __name__ == "__main__":
    main()
