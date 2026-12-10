"""从 8.4 指标重绘状态、梯度和延迟任务结果。"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt

REPORT = ROOT / 'reports/ch08'
FIGURES = REPORT / 'figures'
BLUE, GREEN, ORANGE = '#285981', '#087c71', '#b7552a'


def save(fig, name):
    fig.savefig(FIGURES / f'8_4_{name}.png', dpi=180)
    plt.close(fig)


def recurrence():
    fig, ax = plt.subplots(figsize=(9, 3.35), layout='constrained')
    ax.set(xlim=(0, 10), ylim=(0, 3.5))
    ax.axis('off')
    for i, pos in enumerate([2.25, 5, 7.75], 1):
        for y, text, color in [(2.87, f'输出  O{i}', BLUE), (1.76, f'状态  H{i}', GREEN),
                               (.62, f'输入  X{i}', BLUE)]:
            ax.text(pos, y, text, ha='center', va='center', color=color,
                    bbox=dict(boxstyle='round,pad=.45', fc='#edf5f7', ec=color))
        for low in (.86, 1.98):
            ax.annotate('', xy=(pos,low+.62), xytext=(pos,low),
                        arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.2))
        ax.annotate('', xy=(pos-.62,1.76), xytext=(pos-2.12,1.76),
                    arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.6))
    ax.text(.25, 2.05, 'H0', ha='center', color=GREEN)
    ax.text(5, .07, '每步复用同一组权重，状态随时间更新', ha='center', color='#405767')
    save(fig, 'unroll')


def scalar(record):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    steps = range(1, 6)
    for ax, key, label in zip(axes, ['states','probability_of_one'], ['隐状态 h','下一项为类 1 的概率']):
        for row, color, name in zip(record[key], [BLUE,ORANGE], ['首步 +1','首步 −1']):
            ax.plot(steps, row, 'o-', color=color, label=name)
        ax.set(xlabel='时间步', ylabel=label, xticks=list(steps))
        ax.axhline(0 if key == 'states' else .5, color='#9faeb7', linewidth=.9)
        ax.grid(alpha=.2)
    axes[0].legend()
    save(fig,'history')


def gradients(rows):
    fig, ax = plt.subplots(figsize=(8.6, 3.5), layout='constrained')
    for gain, color in zip((.5, 1, 1.5), (ORANGE, GREEN, BLUE)):
        selected = [row for row in rows if row['gain']==gain]
        ax.semilogy([r['steps'] for r in selected], [r['autograd'] for r in selected],
                    'o-', color=color, label=f'循环倍率 {gain:g}')
    ax.set(xlabel='间隔步数', ylabel='末状态对初始状态的梯度大小')
    ax.grid(alpha=.2)
    ax.legend(loc='lower left')
    save(fig,'gradients')


def delayed(rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.55), layout='constrained')
    recurrent, reset = (rows[name] for name in ('recurrent', 'reset_each'))
    for row, label, color in [(recurrent,'保留状态',BLUE), (reset,'每步重置',ORANGE)]:
        curve = row['train']
        axes[0].semilogy([r['update'] for r in curve], [r['loss'] for r in curve], color=color, label=label)
    axes[0].set(xlabel='整批更新次数', ylabel='训练交叉熵（对数刻度）')
    axes[0].legend()
    axes[0].grid(alpha=.2)
    scores = [recurrent['test'], reset['test'], recurrent['test_with_state_removed']]
    bars = axes[1].bar(['保留状态','每步重置','测试时断开'], [s['correct'] for s in scores],
                      color=[BLUE,ORANGE,GREEN], width=.57)
    axes[1].bar_label(bars, labels=[f"{s['correct']}/{s['count']}" for s in scores], padding=3)
    axes[1].set(ylim=(0,19), ylabel='留出样本正确数', yticks=[0,4,8,12,16])
    save(fig,'delay')


def character_alignment():
    fig, ax = plt.subplots(figsize=(8.6, 2.7), layout='constrained')
    ax.set(xlim=(-1.7, 5.65), ylim=(-.52, 2.55))
    ax.axis('off')
    ax.text(-.5, 1.65, '输入 X', ha='right', color=BLUE)
    ax.text(-.5, .25, '标签 Y', ha='right', color=GREEN)
    for i, (x, y) in enumerate(zip('machin', 'achine')):
        for height, ch, color in [(1.65, x, BLUE), (.25, y, GREEN)]:
            ax.text(i, height, ch, ha='center', va='center', fontsize=16, color=color,
                    bbox=dict(boxstyle='round,pad=.26', fc='#edf5f7', ec=color))
        ax.annotate('', (i,.65), (i,1.25), arrowprops=dict(arrowstyle='->', color='#79939d'))
        ax.text(i, 2.25, f't={i+1}', ha='center', fontsize=10)
    save(fig,'alignment')


if __name__ == '__main__':
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':11,'axes.unicode_minus':False})
    values = json.loads((REPORT/'8_4_metrics.json').read_text(encoding='utf-8'))
    FIGURES.mkdir(parents=True, exist_ok=True)
    recurrence()
    scalar(values['scalar'])
    gradients(values['gradient'])
    delayed(values['delayed']['results'])
    character_alignment()
