"use strict"

// 滑块使用可手算的小例子。实验图只来自 Python，切换图片不会改动任何记录。
const lessons = [
  {
    short: "计算图",
    question: "改写执行方式，损失最低点会变吗？",
    intro: "第 11 章研究参数怎么更新。现在让四条样本共用预测值 w，用平方误差的平均值除以 2 作为损失。先检查两种执行方式是否算出相同损失，再比较快慢。",
    guide: "空心点落在实线上，表示 FX 图和直接执行在这些位置算出相同的损失。找到最低点，看看它对应的预测值。",
    code: ["graph = symbolic_trace(loss)", "value = graph(x, w, y)", "value.backward()"],
    focus: 0,
    explain: "第一行记录乘法、减法、平方和平均等运算的依赖关系。第二行代入实际数据。第三行沿计算过程求梯度。记录成图本身不保证加速。",
    label: "拖动预测值 w，目标为 1、1、1、5",
    scale: [-1, 5, 0.5, 1],
    compute(w) {
      const loss = (3 * (w-1)**2 + (w-5)**2) / 8
      return [w, {"平均损失":loss, "梯度":w-2, "距最低点":Math.abs(w-2)},
              w === 2 ? "猜中三条的代价更高。预测 2 让四条样本的总平方误差最小。" :
              w < 2 ? "梯度为负，减去它会让 w 变大。把滑块向右挪一点试试。" :
              "梯度为正，减去它会让 w 变小。把滑块向左挪一点试试。"]
    },
    change: "把第四个目标改成 9，观察最低点的位置。",
    bridge: "结果对齐了。要比较速度，该在哪一行停表？"
  },
  {
    short: "异步计时",
    question: "Python 返回时，GPU 算完了吗？",
    intro: "CPU 把任务交给 GPU 后可以继续执行。你手里已经有一个结果张量，里面的数值却可能还在路上。让同一趟计算接受两次读表。",
    guide: "两条都从 0 开始。橙条到函数返回，绿条等到确认完成。比较端点，不要相加。CPU 对照中两次读数通常很接近。",
    code: ["wait(x)", "start = now_ms()", "result = compute(x, weight, count)", "wait(result)", "finished = now_ms()"],
    focus: 3,
    explain: "开头等旧任务结束，结尾等本批任务完成。wait 在 CUDA 上调用 synchronize。去掉第二次等待，计时可能只覆盖提交任务的时间。",
    label: "假设任务在第 9 毫秒完成，何时停表？",
    scale: [1, 9, 1, 2],
    compute(t) {
      return [t+" ms", {"读数 / ms":t, "漏算 / ms":9-t, "全程 / ms":9},
              t < 9 ? "现在停表会少算 "+(9-t)+" 毫秒。继续往右移，直到任务完成。" : "此时秒表已经覆盖整趟计算。"]
    },
    change: "将 48 次矩阵乘法减到 12 次。比较确认完成的时间。",
    bridge: "为了计时，最后要等。等待前，CPU 能不能先准备下一批？"
  },
  {
    short: "自动并行",
    question: "把等待挪后，能省多少时间？",
    intro: "GPU 正在算当前批次，CPU 可以先把下一批数据标准化。只要后者不依赖前者的结果，两件事就有机会重叠。",
    guide: "蓝段表示调用计算，绿段表示准备数据。先看橙色等待还剩多少，再比较最右边的总时间。图中记录的是主线程经历的时间。",
    code: ["result = compute(x, weight, count)", "batch = prepare(raw)", "wait(result)"],
    focus: 1,
    explain: "prepare 只需要下一批的 raw。如果它用到了当前的 result，就得保留数据依赖。手册中两种次序的输出都经过核对。",
    label: "假设 GPU 用 8 ms，改变 CPU 准备时间",
    scale: [1, 14, 1, 5],
    compute(t) {
      return [t+" ms", {"串行 / ms":8+t,"理想重叠 / ms":Math.max(8,t),"节省 / ms":Math.min(t,8)},
              t > 8 ? "现在决定结束时间的是 CPU。再加快 GPU，理想总时间也不变。" :
              t < 8 ? "CPU 的准备工作可以藏在 GPU 计算期间。两者同时开始时，较慢的 GPU 决定终点。" : "两边正好同时结束。实际测试还会有提交和调度开销。"]
    },
    change: "只缩短 GPU 计算，观察先做准备后还剩下多少等待。",
    bridge: "如果准备数据最慢，先看看是不是发出了太多小请求。"
  },
  {
    short: "硬件",
    question: "同样的矩阵乘法，为什么整批算更快？",
    intro: "从内存搬数据、调用底层运算都有固定开销。把多行交给一次矩阵乘法，既可以少发请求，也有机会让多条样本复用同一块权重。",
    guide: "在相同的批量下比较两种颜色的高度。纵轴是每条样本平均花费的微秒数。整批更大，单条开销也可能不再下降。",
    code: ["# 逐条取出，分别相乘再拼接", "torch.cat([row[None, :] @ weight for row in x])", "# 所有行共用同一份权重", "x @ weight"],
    focus: 3,
    explain: "@ 做矩阵乘法。上面的写法逐条调用再拼回去，下面一次处理整批。每一行都乘同一张权重表，结果应在浮点误差内对齐。",
    label: "假设总共搬运 4 ms，分几次发？",
    scale: [1, 12, 1, 8],
    compute(t) {
      return [t+" 次", {"启动 / ms":t, "搬运 / ms":4, "总计 / ms":t+4},
              "假设每次启动需要 1 毫秒。把多次请求合在一起，可以节约这部分等待。上图是 CPU 实测，这里只演算固定开销。"]
    },
    change: "把 256 维权重改成 64 维，观察逐行和整批之间的距离。",
    bridge: "同一张权重表可以服务很多行。把行分给两个设备后，梯度怎么合回来？"
  },
  {
    short: "分批求梯度",
    question: "分成两组后，为什么最后一条独占一半权重？",
    intro: "还是 1、1、1、5。按 3 + 1 分开后，若两组各占一半，最后一条就占了整个批次的一半。正确的整批平均要让每条各占四分之一。",
    guide: "看虚线两侧。橙柱是先分给组再平分，绿柱是直接分给每条样本。切成 2 + 2 后，两种方法恰好相同。",
    code: ["local = [gradient(g) for g in groups]", "naive = sum(local) / 2", "weighted = sum(n * g for n, g in", "               zip(sizes, local)) / len(y)"],
    focus: 2,
    explain: "每个局部平均梯度都乘回对应的样本数，先恢复梯度和，再除以总条数。这样，分组方式不会改变每条样本的权重。",
    label: "四条样本不动，移动分组边界",
    scale: [1, 3, 1, 3],
    compute(k) {
      const g = (-1 - (8-k)/(4-k))/2
      return [k+" + "+(4-k), {"末条占比":+(50/(4-k)).toFixed(1)+"%", "按组平均":+g.toFixed(3), "按样本平均":-2},
              k === 2 ? "蓝橙两组恰好一样大，四条各占 25%。换个边界再看。" : "每格标出目标值，宽度表示按组平分后的权重。蓝橙各占一半，组内样本越少，每条就越重。"]
    },
    change: "将 3 + 1 改成 2 + 2，注意两组柱子的高度。",
    bridge: "如果框架已经自动平均了各进程的梯度，损失函数怎么写？"
  },
  {
    short: "DDP 同步",
    question: "两个进程的参数一样，就代表训练对了吗？",
    intro: "DDP 会在反向传播时同步各进程的梯度。若每个进程负责的样本数不同，各自求均值可能改变训练目标。这里用两个真实 CPU 进程检查六次更新。",
    guide: "白点是整批参照。绿线应穿过每一个白点。3 + 1 时橙线偏向 3，2 + 2 时两条线会重合。",
    code: ["errors = (model(x) - y).square() / 2", "loss = errors.sum() * world / total", "loss.backward()", "optimizer.step()"],
    focus: 1,
    explain: "先把局部损失加起来，乘进程数再除以全批样本数。DDP 随后会除以进程数，留下的正好是每条样本相同的权重。",
    label: "固定 3 + 1，逐步查看预测值 w",
    scale: [0, 6, 1, 1],
    compute(t) {
      const p = 1 - 0.5**t
      return ["第 "+t+" 步", {"局部均值":(3*p).toFixed(3),"样本加权":(2*p).toFixed(3),"整批参照":(2*p).toFixed(3)},
              t === 0 ? "两种训练都从 w = 0 出发。" : "学习率 0.5，每步走完剩余距离的一半。看清楚它们分别在靠近 3 和 2。"]
    },
    change: "改成两边各两条。两个进程都在本机运行，启动需要一些时间。",
    bridge: "梯度同步藏在 backward 里。现在把通信拆开，看每一轮都传了什么。"
  },
  {
    short: "参数服务器",
    question: "第一份完整梯度出现后，为什么还要继续传？",
    intro: "参数服务器可以集中收集梯度，再把结果交给每个人。环形同步把求和分摊给邻居。跟踪第 0 块，看看大家何时都拿到了完整的和。",
    guide: "从左往右读。虚线之前逐个累加，之后只分发完整结果。颜色全部变绿，才表示每个人都有这一块的最终值。图为算法模拟。",
    code: ["if phase == \"reduce\":", "    state[right, key] += before[rank, key]", "else:", "    state[right, key] = before[rank, key]"],
    focus: 1,
    explain: "先用 += 把各人的贡献相加，再用 = 把完整和传出去。每轮只读上一轮的快照，信息每次前进一跳。",
    label: "四节点示例，逐轮传递第 0 块",
    scale: [0, 6, 1, 3],
    compute(t) {
      const a = [-1, -1, -1, -5]
      for (let i=1; i<=t; ++i) {
        if (i <= 3) a[i] += a[i-1]
        else a[i-4] = -8
      }
      return ["第 "+t+" 轮", {"节点 0":a[0],"节点 1":a[1],"节点 2":a[2],"节点 3":a[3]},
              t < 3 ? "前 3 轮逐次相加。观察下一轮谁会收到部分和。" : t === 3 ? "节点 3 率先集齐 −8。其余三人仍在等它把结果传回来。" :
              t < 6 ? "现在只传递 −8，重复相加会把同一份贡献算两遍。" : "全部收到 −8。除以四条样本，平均梯度仍然是 12.1 里的 −2。"]
    },
    change: "改成 8 个节点，数据重复一遍。平均梯度不变，通信轮数变成 14。",
    bridge: "下一章做图像增广。若 GPU 一直等图片，先检查下一批能否提前准备。"
  }
]

const files = [
  [
    "01_graph",
    "编译器和解释器",
    "--last 9"
  ],
  [
    "02_async",
    "异步计算",
    "--count 12"
  ],
  [
    "03_parallel",
    "自动并行",
    "--count 12"
  ],
  [
    "04_hardware",
    "硬件",
    "--width 64"
  ],
  [
    "05_split",
    "多GPU训练",
    "--cut 2"
  ],
  [
    "06_ddp",
    "多GPU的简洁实现",
    "--cut 2"
  ],
  [
    "07_server",
    "参数服务器",
    "--workers 8"
  ]
]
const byId = id => document.getElementById(id)
const nav = document.querySelector("nav")
const run = Number(new URLSearchParams(location.search).get("run"))
const knob = byId("knob")
let current = 1
let local = false

lessons.forEach((d,i) => {
  const a = document.createElement("a")
  a.href = "#s"+(i+1)
  a.innerHTML = "<small>12."+(i+1)+"</small>"+d.short
  nav.appendChild(a)
})

function updateDemo() {
  const t = +knob.value
  const [setting, stats, text] = lessons[current-1].compute(t)
  const strip = byId("weights")
  strip.replaceChildren()
  function segment(label, portion, style) {
    const cell = document.createElement("span")
    cell.textContent = label
    cell.style.flex = portion + " 0 0"
    cell.className = style
    strip.appendChild(cell)
  }
  if (current === 5) {
    [1, 1, 1, 5].forEach((y, j) => segment(y, j < t ? 1/t : 1/(4-t), j < t ? "" : "second"))
  }
  if (current === 7) {
    Object.values(stats).forEach((v, j) => {
      const color = v === -8 ? "complete" : j <= t && j > 0 ? "second" : "local"
      segment(v === -8 ? "已集齐" : color === "second" ? "部分和" : "局部值", 1, color)
    })
  }
  byId("setting").textContent = setting
  knob.setAttribute("aria-valuetext", setting)
  byId("values").replaceChildren()
  for (const [key,value] of Object.entries(stats)) {
    const item = document.createElement("div")
    item.innerHTML = "<small>"+key+"</small><b>"+value+"</b>"
    byId("values").appendChild(item)
  }
  byId("response").textContent = text
}

function updatePlot() {
  const prefix = local ? "../../artifacts/ch12/" : ""
  const src = prefix+"figures/12_"+current+".png"
  byId("image").src = src
  byId("zoom").href = src
  byId("tag").textContent = local ? "本次运行" : "讲义原图"
  byId("example").hidden = !local
  byId("switch").textContent = local ? "看讲义图" : "看本次运行"
  byId("switch").hidden = current !== run
}

function render() {
  current = /^#s[1-7]$/.test(location.hash) ? Number(location.hash.slice(2)) : 1
  const i = current-1
  const d = lessons[i]
  const [slug, name, flag] = files[i]
  const title = "12."+current+" "+name
  document.title = title+" · 计算性能"
  for (const a of nav.children) a.removeAttribute("aria-current")
  nav.children[i].setAttribute("aria-current","page")
  nav.children[i].scrollIntoView({inline:"nearest",block:"nearest"})
  for (const id of ["question","intro","guide","explain","label","change","bridge"]) {
    byId(id).textContent = d[id]
  }
  byId("source").href = "../../lessons/ch12/"+slug+".py"
  byId("source").textContent = slug+".py ↗"
  byId("pdf").href = "../../output/pdf/12."+current+"-"+name+"-实验手册.pdf"
  byId("code").replaceChildren()
  d.code.forEach((line,j) => {
    const segment = document.createElement(j === d.focus ? "b" : "span")
    segment.textContent = (j ? "\n" : "") + line
    byId("code").appendChild(segment)
  })
  const command = "& $py lessons/ch12/"+slug+".py "
  byId("commands").textContent = "$py = 'D:/Anaconda/envs/openmmlab/python.exe'\n"+
                                command+"--guided\n"+command+flag
  byId("run").open = false
  byId("image").alt = title+"。"+d.guide
  local = run === current
  updatePlot()
  const [min,max,step,value] = d.scale
  Object.assign(knob,{min,max,step,value})
  updateDemo()
  byId("next").href = "#s"+(current%7+1)
  byId("next").textContent = current === 7 ? "回到 12.1" : "12."+(current+1)+" "+lessons[current].short+" →"
  window.scrollTo(0,0)
}
knob.addEventListener("input",updateDemo)
byId("switch").onclick = () => { local = !local; updatePlot() }
byId("image").onerror = () => {
  if (local) {
    local = false
    updatePlot()
    byId("tag").textContent = "未找到本地图片，显示讲义原图"
    byId("switch").hidden = true
  }
}
window.addEventListener("hashchange",render)
window.addEventListener("resize", () => {
  const active = nav.children[current-1]
  if (active) nav.scrollLeft = active.offsetLeft - nav.offsetLeft - (nav.clientWidth - active.offsetWidth)/2
})
render()
