"use strict"

const el = id => document.getElementById(id)
const sections = el("chapters")
const query = new URLSearchParams(location.search)
const run = Number(query.get("run"))
const highlight = [5,1,5,6,2,5]
let n = 1
let mode = "base"

chapters.forEach((item, i) => {
  const link = document.createElement("a")
  const number = document.createElement("small")
  number.textContent = "16." + (i+1)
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
  const prefix = local ? "../../artifacts/ch16/" : ""
  const stem = "16_"+n+(alt ? "_compare" : "")
  for (const id of ["base","compare","local"]) {
    el(id).setAttribute("aria-pressed",String(id===mode))
  }
  const src = prefix+"figures/"+stem+".png"
  const label = local ? "本次运行" : alt ? "改参结果" : "读图"
  const guide = local ? "这是刚运行的程序生成的图。上方两个按钮可切换讲义中的两组记录，滑块使用默认存档。" :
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
  n = /^#s([1-6])$/.test(location.hash) ? Number(location.hash.slice(2)) : 1
  const d = chapters[n-1]
  const title = "16."+n+" "+d.name
  document.title = title+" · 附录 · 深度学习工具"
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
  el("source").href = "../../lessons/ch16/"+d.slug+".py"
  el("pdf").href = "../../output/pdf/16."+n+"-"+d.name+"-实验手册.pdf"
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
  el("next").href = "#s"+(n%6+1)
  el("next").textContent = n === 6 ? "回顾 16.1" : "16."+(n+1)+" "+chapters[n].short+" →"
  showPlot(n === run ? "local" : n === Number(query.get("compare")) ? "compare" : "base")
  el("finish").hidden = n !== 6
  el("notebook").hidden = n !== 1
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
el("recheck").onclick = () => {
  el("example").open = true
  el("example-title").focus()
  el("example").scrollIntoView({block:"center"})
}
window.addEventListener("resize",navScroll)
window.addEventListener("hashchange",render)
render()
