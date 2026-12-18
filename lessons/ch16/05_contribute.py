"""16.5 在临时 Git 仓库里检查这次修改能否随提交一起交付。无远端。"""
from lab import run, panels, foot, GREEN, ORANGE, BLUE, LOCAL
from pathlib import Path
import json
import os
import subprocess
from tempfile import TemporaryDirectory


def sandbox(repo, stage):
    env = {k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1",GIT_CONFIG_GLOBAL=os.devnull,GIT_TERMINAL_PROMPT="0")
    def git(*args):
        return subprocess.check_output(["git","-c","user.name=Notebook Demo",
            "-c","user.email=example@example.invalid","-c","core.autocrlf=false",*args],
            cwd=repo,env=env,encoding="utf8").rstrip("\r\n")
    git("init","--quiet","--initial-branch=main","--template=")
    assert Path(git("rev-parse","--show-toplevel")).resolve()==repo.resolve()
    assert not git("remote")
    rule = repo/"rule.json"
    def write(k):
        rule.write_bytes((json.dumps({"slope":k})+"\n").encode("ascii"))
    write(2)
    git("add","--","rule.json")
    git("commit","-q","-m","Add original example")
    git("switch","-q","-c","fix-slope")
    def read():
        return [json.loads(s)["slope"]*3 for s in
                (rule.read_text("ascii"),git("show",":rule.json"),git("show","HEAD:rule.json"))]
    history = [read()]
    write(4)
    history.append(read())
    if stage:
        git("add","--","rule.json")
    history.append(read())
    staged = git("diff","--cached","--name-only").splitlines()
    working = git("diff","--name-only").splitlines()
    assert staged == (["rule.json"] if stage else [])
    assert working == ([] if stage else ["rule.json"])
    git("diff","--cached","--check")
    if staged and history[-1][1]==12:
        git("commit","-q","-m","Correct slope and check prediction")
    history.append(read())
    assert history[-1] == ([12,12,12] if stage else [12,6,6])
    return dict(values=history,staged=staged,working=working,
                new_commits=int(git("rev-list","--count","main..HEAD")),remotes=git("remote").splitlines())


def experiment(stage, device):
    LOCAL.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=LOCAL) as folder:
        result = sandbox(Path(folder),stage)
    fig,(ax,) = panels("一次小修正   /   哪个版本已经包含新斜率？",columns=1)
    fig.subplots_adjust(left=.195,right=.94,top=.75,bottom=.26)
    for j,values in enumerate(result["values"]):
        for i,val in enumerate(values):
            ax.barh(i,.96,left=j-.48,height=.93,color=GREEN if val==12 else BLUE)
            ax.text(j,i,str(val),color="white",fontsize=16,weight="bold",va="center",ha="center")
    ax.set(xlim=(-.5,3.5),ylim=(2.5,-.5),yticks=range(3),yticklabels=["工作区","暂存区","最新提交"],
           xticks=range(4),xticklabels=["初始","编辑后","暂存后" if stage else "跳过暂存","提交后" if stage else "检查后"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.set_title("分别读取三个版本，把斜率乘以 3",fontsize=13,pad=14)
    foot(fig,f"蓝色为旧值，绿色为修正值    ·    临时分支新增 {result['new_commits']} 个提交    ·    未推送")
    return fig,result,f"工作区、暂存区、最新提交的最终读数为 {result['values'][-1]}。只在临时仓库验证。"


if __name__=="__main__":
    run(5,"工作区的结果正确，其他人拿到的版本也正确吗？","stage",[1,0],experiment,"是否暂存修正")
