"use strict"

// 只读存档，浏览器离线即可使用。本地的新图可能来自另一台机器或另一组参数。
function explore(n, records, alt, local) {
  const d = records[alt ? 1 : 0]
  const slider = document.getElementById("adjust")
  const control = document.getElementById("control")
  const amount = document.getElementById("amount")
  const result = document.getElementById("result")
  const fmt = x => Math.round(x).toLocaleString("zh-CN")
  const lessons = {
    1() {
      const [slope, last] = d.before
      const x = 3
      const actions = ["生成列表", "只改斜率", alt ? "跳过重算" : "重算列表"]
      const values = [last, last, d.after[1]]
      return ["追踪执行顺序", 2, 1, k => {
        const w = k === 0 ? 2 : slope
        const why = w*x === values[k] ? "这次读到的列表和当前斜率一致。" :
          "改斜率没有重算列表。再运行一次生成 y 的代码，才会得到 12。"
        return [actions[k], "当前 " + w + " × 3 = " + w*x + "，列表末项是 " + values[k] + "。" + why]
      }]
    },
    2() {
      return ["拖动空闲时长，估算费用", d.scenarios.length-1, d.scenarios.findIndex(s => s.idle === d.selected.idle), k => {
        const s = d.scenarios[k]
        const extra = s.total - d.scenarios[0].total
        return [s.idle+" 分钟", "运行 "+s.minutes+" 分钟。计算 "+s.compute.toFixed(2)+" + 存储 "+
          s.storage.toFixed(2)+" = "+s.total.toFixed(2)+" 个假设单位。比立即停机多 "+extra.toFixed(2)+"。"]
      }]
    },
    3() {
      return ["逐步检查续训轨迹", d.baseline.length, d.cut+1, k => {
        const w = k ? d.baseline[k-1] : 0
        const r = k ? d.restored[k-1] : 0
        const label = "第 "+k+" 步"
        if (k <= d.cut) {
          return [label, "当前斜率 "+w.toFixed(5)+"。"+(k < d.cut ?
            "还没切换进程，两条轨迹共用这段训练。" : "此处保存权重与动量，旧动量为 "+d.velocity.toFixed(5)+"。")]
        }
        return [label, "连续训练 "+w.toFixed(5)+"，"+(alt ? "只恢复权重 " : "同时恢复动量 ")+
          r.toFixed(5)+"。绝对差 "+d.delta[k-1].toFixed(5)+"。"+(alt ? "对照默认图，找出首次分叉。" : "两条线重合。")]
      }]
    },
    4() {
      const {cpu, cuda} = d.records
      return ["按批量读实测吞吐量", cpu.length-1, cpu.findIndex(s => s.batch === d.selected), k => {
        const c = cpu[k]
        const label = c.batch+" 条 / 批"
        const start = "CPU 每秒 "+fmt(c.rate)+" 条"
        if (!cuda) return [label, start+"，每步 "+c.ms.toFixed(3)+" 毫秒。本组没有使用 GPU。"]
        const g = cuda[k]
        return [label, start+"，GPU 每秒 "+fmt(g.rate)+" 条。\nGPU 每步 "+g.ms.toFixed(3)+
          " 毫秒，峰值张量显存 "+g.peak_mib.toFixed(2)+" MiB。"]
      }]
    },
    5() {
      const stages = ["初始", "编辑后", alt ? "跳过暂存" : "暂存后", alt ? "检查后" : "提交后"]
      return ["逐次检查 Git 版本", stages.length-1, 2, k => {
        const [work, staged, head] = d.values[k]
        const why = head === 12 ? "新提交已经包含修正。" : staged === 12 ? "暂存区已准备好，最新提交还没变。" :
          work === 12 ? "修正只在工作区。" : "三个版本都还是原来的斜率。"
        return [stages[k], "工作区 "+work+"，暂存区 "+staged+"，最新提交 "+head+"。"+why]
      }]
    },
    6() {
      return ["对照梯度与更新后的斜率", d.steps.length-1, 0, k => {
        const s = d.steps[k]
        const old = k ? d.steps[k-1].w : 0
        const change = .04*s.gradient/s.batch
        return ["第 "+(k+1)+" 步", "本批 "+s.batch+" 条，反传"+(alt?"均值":"总和")+"得到梯度 "+s.gradient.toFixed(4)+
          "。更新时除以 "+s.batch+"。\n"+old.toFixed(4)+" − ("+change.toFixed(4)+") ≈ "+s.w.toFixed(4)+
          "，PyTorch 参照为 "+s.ref.toFixed(4)+"。"]
      }]
    }
  }
  const [label, max, start, read] = lessons[n]()
  control.textContent = (local ? "默认存档 · " : "") + label
  Object.assign(slider, {min:0, max, step:1, value:start})
  slider.oninput = () => {
    const [position, text] = read(Number(slider.value))
    amount.textContent = position
    slider.setAttribute("aria-valuetext",position)
    result.textContent = text
  }
  slider.oninput()
}
