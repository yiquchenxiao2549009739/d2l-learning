"""从 8.7 记录生成反传范围与四个实验对照图。"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt

REPORT = ROOT/'reports/ch08'
FIGURES = REPORT/'figures'
BLUE, ORANGE, GREEN, PURPLE = '#28638b','#bd6234','#168075','#71569b'


def save(fig,name):
    fig.savefig(FIGURES/f'8_7_{name}.png',dpi=180)
    plt.close(fig)


def paths():
    fig,ax=plt.subplots(figsize=(8.8,2.75),layout='constrained')
    ax.set(xlim=(.4,8.9),ylim=(.45,3.55))
    ax.axis('off')
    positions=[3.0+.96*k for k in range(6)]
    for height,label,boundary in [(2.72,'完整反传',()),(1.40,'每 3 步分离',(3,))]:
        ax.text(1.64,height,label,ha='center',va='center',color=BLUE)
        for step,x in enumerate(positions,1):
            ax.text(x,height,str(step),ha='center',va='center',color=BLUE,
                    bbox=dict(boxstyle='round,pad=.3',fc='#edf4f7',ec=BLUE))
            if step>1:
                if step-1 in boundary:
                    ax.text(x-.49,height,'×',ha='center',va='center',color=ORANGE,fontsize=15)
                else:
                    ax.annotate('',(x-.71,height),(x-.25,height),
                                arrowprops=dict(arrowstyle='->',lw=1.45,color=GREEN))
    ax.text(5.4,.57,'箭头指向较早时刻。分离处状态值继续向前传递。',ha='center',color='#465e6a')
    save(fig,'paths')


def random_measure(rows):
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.45),layout='constrained')
    first=rows[0]
    choices=first['fixed']
    axes[0].plot([r['steps'] for r in choices],[r['derivative'] for r in choices],'o-',color=BLUE,label='固定保留')
    axes[0].axhline(first['full'],linestyle='--',color=ORANGE,label='完整梯度')
    axes[0].set(xlabel='末步保留的直接项数',ylabel='梯度')
    axes[0].legend()
    names=[f"{row['keep']:.1f}" for row in rows]
    bars=axes[1].bar(names,[r['exact_std'] for r in rows],color=[ORANGE,GREEN][:len(rows)],width=.50)
    axes[1].bar_label(bars,fmt='%.2f',padding=3)
    axes[1].set(xlabel='边保留概率',ylabel='随机估计量的标准差',ylim=(0,max(r['exact_std'] for r in rows)*1.23))
    for ax in axes:
        ax.grid(axis='y',alpha=.22)
    save(fig,'random')


def spectra(result):
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.45),layout='constrained')
    for mode,color,caption in [('decay',BLUE,'谱半径 0.8'),('growth',ORANGE,'谱半径 1.15'),('tie',GREEN,'并列主模 0.85')]:
        rows=[r for r in result['symmetric'] if r['mode']==mode]
        axes[0].semilogy([r['steps'] for r in rows],[r['norm'] for r in rows],'o-',color=color,label=caption)
    axes[0].set(xlabel='矩阵幂次数 k',ylabel='对称矩阵作用后的向量范数')
    axes[0].legend()
    rows=result['nonnormal']
    axes[1].plot([r['steps'] for r in rows],[r['operator_norm'] for r in rows],'o-',color=PURPLE)
    axes[1].axhline(1,linestyle='--',color='#9caeb7')
    axes[1].set(xlabel='矩阵幂次数 k',ylabel='非正规矩阵的算子范数')
    for ax in axes:
        ax.grid(axis='y',alpha=.22)
    save(fig,'spectra')


def delayed(result):
    fig,ax=plt.subplots(figsize=(8.8,3.45),layout='constrained')
    for row,label,color in [(result['runs'][0],'跨度 1、5、10 重合',ORANGE),(result['runs'][-1],'跨度 20',BLUE)]:
        trace=row['curve']
        ax.semilogy([r['update'] for r in trace],[r['loss'] for r in trace],'o-',markersize=3,label=label,color=color)
    ax.set(xlabel='参数更新次数',ylabel='末步半均方误差（对数刻度）')
    ax.legend()
    ax.grid(alpha=.22)
    save(fig,'delay')


def vocabulary(result):
    fig,ax=plt.subplots(figsize=(8.8,3.45),layout='constrained')
    for row,color in zip(result['runs'],[BLUE,ORANGE,GREEN,PURPLE]):
        record=row['history']
        ax.plot([r['epoch'] for r in record],[r['validation']['perplexity'] for r in record],
                'o-',label=f"跨度 {row['span']}",markersize=3,color=color)
    ax.set(xlabel='轮数（每轮同样 4 次更新）',ylabel='冻结验证 PPL')
    ax.legend(ncol=2)
    ax.grid(alpha=.22)
    save(fig,'characters')


if __name__=='__main__':
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':11,'axes.unicode_minus':False})
    result=json.loads((REPORT/'8_7_metrics.json').read_text(encoding='utf-8'))
    FIGURES.mkdir(parents=True,exist_ok=True)
    paths()
    random_measure(result['random'])
    spectra(result['spectra'])
    delayed(result['delay'])
    vocabulary(result['characters'])
