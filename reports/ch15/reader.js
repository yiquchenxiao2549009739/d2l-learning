"use strict"

const el = id => document.getElementById(id)
const sections = el("chapters")
const query = new URLSearchParams(location.search)
const run = Number(query.get("run"))
const highlight = [3,5,4,0,3,2,1]
let n = 1
let mode = "base"

chapters.forEach((item, i) => {
  const link = document.createElement("a")
  const number = document.createElement("small")
  number.textContent = "15." + (i+1)
  link.append(number, item.short)
  link.href = "#s" + (i+1)
  link.title = item.name
  sections.append(link)
})

function showPlot(next) {
  mode = next
  const d = chapters[n-1]
  const local = mode === "local"
  const alt = mode === "compare"
  const prefix = local ? "../../artifacts/ch15/" : ""
  const stem = "15_"+n+(alt ? "_compare" : "")
  for (const id of ["base","compare","local"]) {
    el(id).setAttribute("aria-pressed",String(id===mode))
  }
  const src = prefix+"figures/"+stem+".png"
  const label = local ? "本次运行" : alt ? "改参结果" : "读图"
  const guide = local ? "这是刚运行的程序生成的图。上方两个按钮可切换讲义里的真实对照记录。" :
                         alt ? d.contrast : d.guide
  el("plot").src = src
  el("plot").alt = d.name+"。"+guide
  el("zoom").href = src
  const strong = document.createElement("strong")
  strong.textContent = label
  el("guide").replaceChildren(strong,guide)
  explore(n, d.readings, alt, local)
}

function navScroll() {
  const current = sections.children[n-1]
  sections.scrollLeft = current.offsetLeft - sections.offsetLeft - (sections.clientWidth-current.offsetWidth)/2
}

function render() {
  n = /^#s([1-7])$/.test(location.hash) ? Number(location.hash.slice(2)) : 1
  const d = chapters[n-1]
  const title = "15."+n+" "+d.name
  document.title = title+" · 自然语言处理 · 应用"
  for (const item of sections.children) item.removeAttribute("aria-current")
  sections.children[n-1].setAttribute("aria-current","page")
  el("mark").textContent = title
  for (const id of ["question","intro","principle","change","transition"]) {
    el(id).textContent = d[id]
  }
  el("example").open = false
  el("example-title").textContent = "看例子 · " + d.title
  const table = el("examples")
  table.replaceChildren()
  table.createCaption().textContent = d.caption
  const head = table.createTHead()
  const body = table.createTBody()
  d.rows.forEach((row,i) => {
    const tr = (i ? body : head).insertRow()
    for (const value of row) {
      const cell = document.createElement(i ? "td" : "th")
      cell.textContent = value
      tr.append(cell)
    }
  })
  el("worked").textContent = d.worked
  el("tip").textContent = d.tip
  el("source").href = "../../lessons/ch15/"+d.slug+".py"
  el("pdf").href = "../../output/pdf/15."+n+"-"+d.name+"-实验手册.pdf"
  el("base").textContent = "默认  "+d.options[0]
  el("compare").textContent = "对照  "+d.options[1]
  el("local").hidden = n !== run
  el("code").replaceChildren()
  d.code.split("\n").forEach((line,i) => {
    const row = document.createElement(i===highlight[n-1] ? "b":"span")
    row.textContent = (i ? "\n":"")+line
    el("code").append(row)
  })
  el("line1").textContent = d.explain[0]
  el("line2").textContent = d.explain[1]
  el("how").open = false
  el("commands").textContent = d.commands[0]
  el("expected").textContent = d.expected
  el("task").textContent = d.exercise
  el("check").textContent = d.commands[1]
  el("next").href = "#s"+(n%7+1)
  el("next").textContent = n === 7 ? "回顾 15.1" : "15."+(n+1)+" "+chapters[n].short+" →"
  showPlot(n === run ? "local" : n === Number(query.get("compare")) ? "compare" : "base")
  review(n)
  navScroll()
  window.scrollTo(0,0)
}

for (const id of ["base","compare","local"]) el(id).onclick = () => showPlot(id)
el("plot").onerror = () => {
  if (mode === "local") {
    showPlot("base")
    el("local").hidden = true
    el("guide").textContent = "本地实验图尚未生成，这里显示默认结果。"
  }
}
window.addEventListener("resize",navScroll)
window.addEventListener("hashchange",render)
render()
