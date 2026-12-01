// Build one HTML page from handbook/*.md: node build.mjs <handbook_dir> <out.html> <commit> [team|faculty]
//   team     the full handbook (every chapter, quizzes, the review-preparation chapter 13)
//   faculty  the same chapters for sharing with faculty: without chapter 13, the end-of-chapter quizzes
//            and the passages marked <!-- team-only --> ... <!-- /team-only --> in the markdown
import fs from "fs";
import path from "path";
import MarkdownIt from "markdown-it";
import katex from "katex";

const [, , DIR, OUT, COMMIT, AUDIENCE = "team"] = process.argv;
if (!["team", "faculty"].includes(AUDIENCE)) throw new Error(`unknown audience '${AUDIENCE}' (team | faculty)`);

// [file, id, sidebar label (null = from the h1), sidebar group]; group "defence" is left out of the faculty edition
const FILES = [
  ["01-overview.md", "ch-01", null, "start"],
  ["00a-prerequisites-ml.md", "pre-a", "Machine-learning basics", "prereq"],
  ["00b-prerequisites-automl.md", "pre-b", "AutoML & hyperparameter search", "prereq"],
  ["00c-prerequisites-evolutionary.md", "pre-c", "Evolutionary algorithms & bandits", "prereq"],
  ["02-architecture.md", "ch-02", null, "handbook"],
  ["03-engine-internals.md", "ch-03", null, "handbook"],
  ["04-optimizers.md", "ch-04", null, "handbook"],
  ["05-search-space-and-evaluators.md", "ch-05", null, "handbook"],
  ["06-api-and-dashboard.md", "ch-06", null, "handbook"],
  ["07-experiments.md", "ch-07", null, "handbook"],
  ["08-results.md", "ch-08", null, "handbook"],
  ["08b-results-v3.md", "ch-08b", null, "handbook"],
  ["08c-corrections-timeline.md", "ch-08c", null, "handbook"],
  ["08d-corrections-explained.md", "ch-08d", null, "handbook"],
  ["09-comparative-analysis.md", "ch-09", null, "handbook"],
  ["10-paper.md", "ch-10", null, "handbook"],
  ["11-papers.md", "ch-11", null, "handbook"],
  ["12-setup-and-usage.md", "ch-12", null, "handbook"],
  ["commands.md", "commands", "Commands", "handbook"],
  ["13-panel-defense-qa.md", "ch-13", null, "defence"],
];
const ID_OF = Object.fromEntries(FILES.map(([f, id]) => [f, id]));

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const slug = (s) => s.toLowerCase().replace(/<[^>]+>/g, "").replace(/[`*_~$\\]/g, "")
  .replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60) || "s";

// ---- math: pull $$..$$ / $..$ out of non-code text, render as MathML afterwards
function extractMath(src, store) {
  const parts = src.split(/(```[\s\S]*?```)/g);
  return parts.map((part, i) => {
    if (i % 2 === 1) return part;                                // fenced code
    const codes = [];
    let t = part.replace(/`[^`\n]*`/g, (m) => { codes.push(m); return `CODEPH${codes.length - 1}X`; });
    t = t.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => { store.push([tex, true]); return `MATHPH${store.length - 1}X`; });
    t = t.replace(/\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (_, tex) => { store.push([tex, false]); return `MATHPH${store.length - 1}X`; });
    return t.replace(/CODEPH(\d+)X/g, (_, n) => codes[+n]);
  }).join("");
}
const renderMath = (html, store) => html.replace(/MATHPH(\d+)X/g, (_, n) => {
  const [tex, display] = store[+n];
  return katex.renderToString(tex, { output: "mathml", displayMode: display, throwOnError: false });
});

// plain text of a heading for the sidebar: markdown emphasis, code ticks, HTML tags and math placeholders removed
const plain = (s) => s.replace(/MATHPH\d+X/g, "").replace(/<[^>]+>/g, "").replace(/[`*]/g, "")
  .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1").trim();

function makeMd(chapId, subs = []) {
  const md = new MarkdownIt({ html: true, linkify: false, typographer: false });
  const used = new Set();
  md.renderer.rules.heading_open = (tokens, idx, opts, env, self) => {
    const t = tokens[idx];
    const text = tokens[idx + 1].content;
    let id = t.tag === "h1" ? chapId : `${chapId}--${slug(text)}`;
    let k = 2;
    while (used.has(id)) id = `${chapId}--${slug(text)}-${k++}`;
    used.add(id);
    t.attrSet("id", id);
    if (t.tag === "h2") subs.push([id, plain(text)]);            // the chapter's sections, for the sidebar
    return self.renderToken(tokens, idx, opts);
  };
  md.renderer.rules.link_open = (tokens, idx, opts, env, self) => {
    const t = tokens[idx];
    const href = t.attrGet("href") || "";
    const m = href.match(/^(?:\.\/)?([\w.-]+\.md)(#.*)?$/);
    if (m && ID_OF[m[1]]) t.attrSet("href", "#" + ID_OF[m[1]]);
    else if (/^https?:/.test(href)) { t.attrSet("target", "_blank"); t.attrSet("rel", "noopener"); }
    return self.renderToken(tokens, idx, opts);
  };
  md.renderer.rules.fence = (tokens, idx) => {
    const t = tokens[idx];
    const lang = (t.info || "").trim().split(/\s+/)[0];
    if (lang === "mermaid") return `<div class="diagram"><pre class="mermaid">${esc(t.content)}</pre></div>\n`;
    return `<div class="code"><pre><code>${esc(t.content)}</code></pre></div>\n`;
  };
  md.renderer.rules.image = (tokens, idx) => {
    const t = tokens[idx];
    const src = t.attrGet("src") || "";
    const alt = esc(t.content || "");
    const file = path.join(DIR, src);
    if (!/^https?:/.test(src) && fs.existsSync(file)) {
      const ext = path.extname(file).slice(1).toLowerCase();
      const mime = ext === "svg" ? "image/svg+xml" : ext === "jpg" ? "image/jpeg" : "image/" + ext;
      return `<figure class="fig"><img src="data:${mime};base64,${fs.readFileSync(file).toString("base64")}" alt="${alt}" loading="lazy"></figure>`;
    }
    return `<img src="${esc(src)}" alt="${alt}">`;
  };
  md.renderer.rules.table_open = () => `<div class="table-wrap"><table>\n`;
  md.renderer.rules.table_close = () => `</table></div>\n`;
  return md;
}

// the markdown for this edition: team keeps everything (only the marker lines go); faculty drops the marked
// passages and the quiz at the end of each chapter
function forAudience(src) {
  if (AUDIENCE === "team") return src.replace(/^[ \t]*<!-- \/?team-only -->[ \t]*\r?\n/gm, "");
  return src
    .replace(/^[ \t]*<!-- team-only -->[ \t]*\r?\n[\s\S]*?^[ \t]*<!-- \/team-only -->[ \t]*\r?\n?/gm, "")
    .replace(/\n(?:---[ \t]*\r?\n\s*)?## Quiz\b[\s\S]*$/, "\n");
}
// {{#team}} ... {{/team}} and {{#faculty}} ... {{/faculty}} blocks of the template
const templateFor = (t) => t
  .replace(/{{#(team|faculty)}}([\s\S]*?){{\/\1}}/g, (_, who, body) => (who === AUDIENCE ? body : ""));

const sections = [];
const nav = { start: [], prereq: [], handbook: [], defence: [] };
for (const [file, id, label, group] of FILES) {
  if (AUDIENCE === "faculty" && group === "defence") continue;
  const src = forAudience(fs.readFileSync(path.join(DIR, file), "utf8"));
  const h1 = (src.match(/^#\s+(.+)$/m) || [, file])[1].trim();
  const num = (h1.match(/^(\d\d[a-z]?)\s+—\s+/) || [])[1] || "";
  const title = label || h1.replace(/^\d\d[a-z]?\s+—\s+/, "");
  const store = [];
  const subs = [];
  const html = renderMath(makeMd(id, subs).render(extractMath(src, store)), store);
  sections.push(`<section class="chapter" id="sec-${id}" data-num="${num}">\n${html}</section>`);
  const subList = subs.length
    ? `<ol class="sub">${subs.map(([sid, text]) => `<li><a href="#${sid}" data-sub="${sid}">${esc(text)}</a></li>`).join("")}</ol>`
    : "";
  nav[group].push(`<li data-chapter="${id}"><a href="#${id}" data-target="${id}" title="${esc(title)}"><span class="n">${num || ({ commands: "cmd" })[id] || "·"}</span><span>${esc(title)}</span></a>${subList}</li>`);
}
// every link to a chapter must land on a chapter of this edition
const ids = new Set(sections.map((s) => s.match(/id="sec-([^"]+)"/)[1]));
for (const s of sections) for (const [, target] of s.matchAll(/href="#((?:ch|pre)-[0-9a-z]+)"/g)) {
  if (!ids.has(target)) throw new Error(`${AUDIENCE} edition links to the missing chapter #${target}`);
}

// the project logo (handbook/figures/logo.png, 160 px) and the tab icon (logo-64.png), inlined so the page stays one file
const dataUri = (f) => "data:image/png;base64," + fs.readFileSync(path.join(DIR, "figures", f)).toString("base64");
const template = templateFor(fs.readFileSync(new URL("./template.html", import.meta.url), "utf8"));
const out = template
  .replace("{{NAV_START}}", nav.start.join("\n"))
  .replace("{{NAV_HANDBOOK}}", nav.handbook.join("\n"))
  .replace("{{NAV_DEFENCE}}", nav.defence.join("\n"))
  .replace("{{NAV_PREREQ}}", nav.prereq.join("\n"))
  .replace("{{SECTIONS}}", () => sections.join("\n"))
  .replace(/{{LOGO}}/g, dataUri("logo.png"))
  .replace(/{{FAVICON}}/g, dataUri("logo-64.png"))
  .replace(/{{COMMIT}}/g, COMMIT);
fs.writeFileSync(OUT, out);
console.log("wrote", OUT, (out.length / 1024).toFixed(0) + " KB");
