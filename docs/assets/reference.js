"use strict";

const $ = selector => document.querySelector(selector);
const all = selector => Array.from(document.querySelectorAll(selector));
const tr = (zh, en) => html.lang === "en" ? en : zh;
const root = document.body.dataset.root;
const sections = all(".entry");
const finder = $("#finder");
const field = $("#query");
const results = $("#results");
const sidebar = $("#sidebar");
const menu = $("#menu");

function currentEntry() {
  const cutoff = $("header").offsetHeight + 30;
  return sections.find(section => section.getBoundingClientRect().bottom > cutoff);
}

function markSection() {
  const entry = currentEntry();
  if (!entry) return;
  for (const link of all("aside a")) {
    link.classList.toggle("active", link.hash === "#" + entry.id);
  }
}

function updateLinks() {
  // Internal links become absolute after the first update. Refresh them on every switch.
  const site = new URL(root || "./", location.href);
  for (const a of all("a[href]")) {
    if (a.getAttribute("href").startsWith("#")) continue;
    const url = new URL(a.href);
    if (url.protocol !== site.protocol || url.host !== site.host ||
        !url.pathname.startsWith(site.pathname)) continue;
    url.searchParams.set("lang", html.lang);
    url.searchParams.set("theme", html.dataset.theme);
    a.href = url.href;
  }
}

function applySettings() {
  const {zh, en} = document.body.dataset;
  document.title = tr(zh, en) + " · GrayAI";
  for (const button of all("[data-lang]")) {
    button.setAttribute("aria-pressed", button.dataset.lang === html.lang);
  }
  $("#search").setAttribute("aria-label", tr("搜索文档", "Search documentation"));
  field.placeholder = tr("搜索模块、接口或关键词", "Search modules, APIs or keywords");
  for (const button of all(".copy, #theme, #menu")) {
    button.title = button.querySelector('span[lang="' + html.lang + '"]').textContent;
  }
  updateLinks();
  markSection();
}

function changeSetting(key, value) {
  const entry = currentEntry();
  const top = entry?.getBoundingClientRect().top;
  if (key === "lang") html.lang = value;
  else html.dataset.theme = value;
  try { localStorage.setItem("grayai-" + key, value); } catch {}
  const url = new URL(location.href);
  url.searchParams.set(key, value);
  try { history.replaceState(null, "", url); } catch {
    // Some browsers restrict changing file URL queries with the History API.
    location.replace(url);
  }
  applySettings();
  if (entry) window.scrollBy(0, entry.getBoundingClientRect().top - top);
}

for (const button of all("[data-lang]")) {
  button.onclick = () => changeSetting("lang", button.dataset.lang);
}
$("#theme").onclick = () => changeSetting("theme", html.dataset.theme === "light" ? "dark" : "light");

function toggleMenu(open) {
  menu.setAttribute("aria-expanded", open);
  document.body.classList.toggle("open", open);
  if (open) sidebar.querySelector("[aria-current]")?.focus();
}
menu.onclick = () => toggleMenu(!document.body.classList.contains("open"));
$("#shade").onclick = () => toggleMenu(false);
sidebar.onclick = event => { if (event.target.closest("a")) toggleMenu(false); };
$(".jump")?.addEventListener("click", event => {
  if (event.target.closest("a")) $(".jump").open = false;
});

function selectResult(link) {
  results.querySelector(".selected")?.classList.remove("selected");
  if (link) {
    link.classList.add("selected");
    link.scrollIntoView({block:"nearest"});
  }
}

function renderResults() {
  const term = field.value.trim().toLowerCase();
  const terms = term.split(/\s+/);
  const hits = [];
  for (const row of referenceIndex) {
    const [path, name, zh, en, extra] = row;
    const haystack = [name, zh, en, extra].join(" ").toLowerCase();
    if (!terms.every(word => haystack.includes(word))) continue;
    if (!term && path.includes("#")) continue;
    const symbol = name.split(".").pop().toLowerCase();
    const score = symbol === term ? 0 : symbol.startsWith(term) ? 1 :
      name.toLowerCase().includes(term) || zh.includes(term) || en.toLowerCase().includes(term) ? 2 : 3;
    hits.push({path, name, text:tr(zh,en), score});
  }
  results.replaceChildren();
  if (!hits.length) {
    const message = document.createElement("p");
    message.textContent = tr("没有匹配项，请尝试其他关键词。", "No matches. Try another keyword.");
    results.append(message);
  }
  for (const item of hits.sort((a,b) => a.score - b.score)) {
    const link = document.createElement("a");
    const title = document.createElement("strong");
    title.textContent = item.name || item.text;
    link.append(title);
    if (item.name) {
      const description = document.createElement("small");
      description.textContent = item.text;
      link.append(description);
    }
    link.href = root + item.path;
    results.append(link);
  }
  updateLinks();
  selectResult(results.querySelector("a"));
}

function openSearch() {
  toggleMenu(false);
  finder.showModal();
  field.value = "";
  field.focus();
  renderResults();
}
$("#search").onclick = openSearch;
$("#close").onclick = () => finder.close();
finder.onclick = event => {
  if (event.target === finder || event.target.closest("a")) finder.close();
};
field.oninput = renderResults;
field.onkeydown = event => {
  const active = results.querySelector(".selected");
  if (!active) return;
  if (event.key === "Enter") active.click();
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    selectResult(event.key === "ArrowDown" ? active.nextElementSibling || results.firstElementChild :
      active.previousElementSibling || results.lastElementChild);
  }
};
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !finder.open) {
    toggleMenu(false);
    menu.focus();
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    if (!finder.open) openSearch();
  }
});

let timer;
for (const pre of all("pre")) {
  const button = $("#copy").content.firstElementChild.cloneNode(true);
  if (pre.querySelector(".import")) {
    button.querySelector("[lang=zh-CN]").textContent = "复制导入语句";
    button.querySelector("[lang=en]").textContent = "Copy import";
  }
  button.onclick = async () => {
    const code = pre.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent.trimEnd());
      $("#toast").textContent = code.classList.contains("import") ?
        tr("已复制导入语句", "Import copied") : tr("已复制", "Copied");
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      $("#toast").textContent = tr("已选中，请手动复制", "Selected. Copy manually.");
    }
    clearTimeout(timer);
    timer = setTimeout(() => $("#toast").textContent = "", 2000);
  };
  pre.append(button);
}

applySettings();
if (sections.length) window.addEventListener("scroll", markSection, {passive:true});
const active = sidebar.querySelector("[aria-current]");
if (active && active.offsetTop > sidebar.clientHeight - 55) {
  sidebar.scrollTop = active.offsetTop - sidebar.clientHeight / 2;
}
