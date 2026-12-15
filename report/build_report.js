// Builds report/SAMVAAD_Minor_Project_Report.docx from content.js, report/figures/*.png and report/assets/.
// Usage (docx npm package must be resolvable, e.g. NODE_PATH=<dir>/node_modules):  node report/build_report.js
// Layout is kept to features that survive a Google Docs import (tables, shading, paragraph borders, tab stops).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun, Table, TableRow, TableCell,
  WidthType, BorderStyle, ShadingType, Footer, Header, PageNumber, NumberFormat, LevelFormat, VerticalAlign,
  TabStopType, HeightRule,
} = require("docx");
const C = require("./content.js");

const HERE = __dirname;
const FIG = path.join(HERE, "figures");
const LOGO = path.join(HERE, "assets", "nitj_logo.png");
const FONT = "Times New Roman";
const TEXT_W = 11906 - 1800 - 1440; // A4 minus 1.25" binding margin and 1" right margin = 8666 DXA

const NAVY = "1F3864", BLUE = "2E5597", ACCENT = "E8711A", LIGHT = "EEF3FB", NOTE = "FFF4EC", ALT = "F5F8FC",
  GRID = "BFC8D6", GREY = "595959";

// ---------- citations (IEEE: numbered in order of first use) ----------
const order = [];
function cite(text) {
  return text.replace(/\[@([a-z0-9]+)\]/g, (_, k) => {
    if (!C.REFS[k]) throw new Error("unknown reference " + k);
    if (!order.includes(k)) order.push(k);
    return `[${order.indexOf(k) + 1}]`;
  });
}

// ---------- figure / table numbering: content uses "Figure 3.1", the report numbers 1, 2, 3 ... ----------
const CONTRIB_CAPTION = "Table C.1: Contribution of each team member";
const NUM = { Figure: {}, Table: {} };
for (const b of C.CHAPTERS) {
  if (b.t === "fig" || b.t === "figrow" || b.t === "table") {
    const [, kind, label] = b.caption.match(/^(Figure|Table) (\S+):/);
    if (NUM[kind][label]) throw new Error(`duplicate ${kind} label ${label}`);
    NUM[kind][label] = Object.keys(NUM[kind]).length + 1;
  }
}
NUM.Table["C.1"] = Object.keys(NUM.Table).length + 1;
function renumber(text) {
  return text.replace(/\b(Figure|Table)(s?) ((?:\d+|[A-C])\.\d+(?:\s*(?:,|and|to)\s*(?:\d+|[A-C])\.\d+)*)/g, (m, kind, pl, labels) =>
    `${kind}${pl} ` + labels.replace(/(?:\d+|[A-C])\.\d+/g, (l) => {
      if (!NUM[kind][l]) throw new Error(`unknown ${kind} ${l} in: ${text.slice(0, 60)}`);
      return String(NUM[kind][l]);
    }));
}

// ---------- layout log: every block with its size, read by paginate.py to compute the page numbers ----------
const LAYOUT = [];
const L = (o) => { LAYOUT.push(o); return o; };
const plain = (t) => renumber(cite(String(t))).replace(/\*\*?/g, "");
const PAGES_FILE = path.join(HERE, "pages.json");
const PAGES = fs.existsSync(PAGES_FILE) ? JSON.parse(fs.readFileSync(PAGES_FILE, "utf8")) : {};
const lp = (text, size, o = {}) => ({ text: plain(text), size, line: o.line ?? 240, before: o.before ?? 0, after: o.after ?? 0,
  w: o.w ?? TEXT_W, bold: !!o.bold, extra: o.extra ?? 0, img: o.img ?? 0 });
const lpara = (text, size, o = {}) => L({ k: "p", ...lp(text, size, o), keepNext: !!o.keepNext, pb: !!o.pb, mark: o.mark });
// generic table entry: rows of cells, each cell = { w, pad: [top, bottom, left, right], paras: [lp(...)] }
const ltable = (rows, repeatHeader = false) => L({ k: "table", rows, repeatHeader });

// ---------- inline runs: **bold**, *italic* ----------
function runs(text, base = {}) {
  const out = [];
  for (const part of renumber(cite(text)).split(/(\*\*[^*]+\*\*|\*[^*]+\*)/)) {
    if (!part) continue;
    if (part.startsWith("**")) out.push(new TextRun({ ...base, text: part.slice(2, -2), bold: true }));
    else if (part.startsWith("*")) out.push(new TextRun({ ...base, text: part.slice(1, -1), italics: true }));
    else out.push(new TextRun({ ...base, text: part }));
  }
  return out;
}

const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: none, bottom: none, left: none, right: none };
const line = (color, size = 6) => ({ style: BorderStyle.SINGLE, size, color, space: 4 });

const P = (text, o = {}) => { lpara(text, 24, { line: 360, after: 120, before: o.spacing?.before ?? 0, pb: !!o.pageBreakBefore });
  return new Paragraph({ style: "Body", children: runs(text), ...o }); };
const T = (text, size, o = {}) => (lpara(text, size, { line: o.line || 276, before: o.before || 0, after: o.after || 0, bold: o.bold,
  keepNext: o.keepNext, extra: o.rule ? 110 : 0 }), new Paragraph({
  alignment: o.align ?? AlignmentType.CENTER, spacing: { before: o.before || 0, after: o.after || 0, line: o.line || 276 },
  border: o.rule ? { bottom: line(o.rule, 12) } : undefined, keepNext: !!o.keepNext,
  children: [new TextRun({ text, font: FONT, size, bold: !!o.bold, italics: !!o.italics, color: o.color || "000000" })],
}));
const blank = (n = 1) => Array.from({ length: n }, () => (lpara("", 24), new Paragraph({ children: [] })));

const SMALL = new Set(["and", "or", "of", "the", "to", "in", "for", "a", "an", "on"]);
const titleCase = (s) => s.toLowerCase().split(" ").map((w, i) => (i && SMALL.has(w) ? w : w[0].toUpperCase() + w.slice(1))).join(" ");

let firstInSection = true;
function heading1(text) {
  const out = [];
  const m = text.match(/^CHAPTER (\d+): (.+)$/);
  const mark = m ? `Chapter ${m[1]}: ${titleCase(m[2])}` : titleCase(text);
  if (m) {
    lpara(`CHAPTER ${m[1]}`, 26, { before: 120, after: 40, bold: true, keepNext: true, pb: !firstInSection });
    lpara(titleCase(m[2]), 40, { line: 276, after: 360, bold: true, extra: 110, keepNext: true, mark });
    out.push(new Paragraph({ pageBreakBefore: !firstInSection, keepNext: true, spacing: { before: 120, after: 40 },
      children: [new TextRun({ text: `CHAPTER ${m[1]}`, font: FONT, size: 26, bold: true, color: ACCENT })] }));
    out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(titleCase(m[2]))] }));
  } else {
    lpara(titleCase(text), 40, { line: 276, after: 360, bold: true, extra: 110, keepNext: true, pb: !firstInSection, mark });
    out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: !firstInSection, children: [new TextRun(titleCase(text))] }));
  }
  firstInSection = false;
  return out;
}
const H2 = (text) => (lpara(text, 28, { line: 276, before: 320, after: 120, bold: true, keepNext: true, mark: text }), new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] }));
const H3 = (text) => (lpara(text, 24, { line: 276, before: 200, after: 100, bold: true, keepNext: true }),
  new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(text)] }));
const bullet = (text, o = {}) => (o.style ? 0 : lpara(text, 24, { line: 360, after: o.after ?? 60, w: TEXT_W - 500 }), new Paragraph({ style: o.style || "Body", numbering: { reference: "bul", level: 0 },
  spacing: { after: o.after ?? 60 }, children: runs(text) }));

// ---------- tables ----------
const gridLine = { style: BorderStyle.SINGLE, size: 4, color: GRID };
const gridBorders = { top: gridLine, bottom: gridLine, left: gridLine, right: gridLine };
function cell(content, width, { head = false, fill, align } = {}) {
  const paras = Array.isArray(content)
    ? content.map((t) => bullet(t, { style: "TableText", after: 40 }))
    : [new Paragraph({ style: "TableText", alignment: align ?? (head ? AlignmentType.CENTER : AlignmentType.LEFT),
      children: runs(String(content), head ? { bold: true, color: "FFFFFF" } : {}) })];
  return new TableCell({
    borders: gridBorders, width: { size: width, type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    shading: head ? { fill: NAVY, type: ShadingType.CLEAR, color: "auto" } : fill ? { fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 70, bottom: 70, left: 110, right: 110 }, children: paras,
  });
}
function fitWidths(widths) {
  const sum = widths.reduce((a, b) => a + b, 0);
  const w = widths.map((x) => Math.round((x * TEXT_W) / sum));
  w[w.length - 1] += TEXT_W - w.reduce((a, b) => a + b, 0);
  return w;
}
function table(head, rows, widths) {
  widths = fitWidths(widths);
  const lcell = (c, w, bold) => ({ w, pad: [70, 70, 110, 110], paras: Array.isArray(c)
    ? c.map((t) => lp(t, 21, { line: 264, after: 40, w: w - 220 - 500 })) : [lp(c, 21, { line: 264, w: w - 220, bold })] });
  ltable([head.map((h, i) => lcell(h, widths[i], true)), ...rows.map((r) => r.map((t, i) => lcell(t, widths[i])))], true);
  return new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, widths[i], { head: true })) }),
      ...rows.map((r, k) => new TableRow({ cantSplit: true,
        children: r.map((t, i) => cell(t, widths[i], { fill: k % 2 ? ALT : undefined })) })),
    ],
  });
}
function caption(style, text) {
  text = renumber(text);
  if (style === "FigCaption") lpara(text, 21, { before: 40, after: 280 });
  else lpara(text, 21, { before: 220, after: 100, keepNext: true });
  const i = text.indexOf(":");
  return new Paragraph({ style, keepNext: style === "TblCaption", children: [
    new TextRun({ text: text.slice(0, i + 1) + " ", bold: true, color: NAVY }), ...runs(text.slice(i + 1).trim()) ] });
}

// ---------- figures ----------
const pngSize = (f) => { const b = fs.readFileSync(f); return [b.readUInt32BE(16), b.readUInt32BE(20)]; };
function image(f, width, o = {}) {
  const [w, h] = pngSize(f);
  return new ImageRun({ type: "png", data: fs.readFileSync(f), transformation: { width, height: Math.round((width * h) / w) },
    altText: { title: o.title || path.basename(f), description: o.title || path.basename(f), name: path.basename(f) } });
}
const FIG_SCALE = 0.9; // all figures slightly smaller than written in content.js, to keep the report under 50 pages
function figure(file, cap, width = 540) {
  const [pw, ph] = pngSize(path.join(FIG, file));
  lpara("", 24, { before: 160, after: 60, keepNext: true, img: Math.round((width * FIG_SCALE * ph) / pw) * 15 });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 60 },
      children: [image(path.join(FIG, file), Math.round(width * FIG_SCALE), { title: cap })] }),
    caption("FigCaption", cap),
  ];
}
// two screenshots side by side at the same height, labelled (a) and (b), one caption
function figrow(files, height, cap) {
  const widths = files.map((f) => { const [w, h] = pngSize(path.join(FIG, f)); return Math.round((height * w) / h); });
  const cw = fitWidths(widths);
  ltable([files.map((f, i) => ({ w: cw[i], pad: [0, 0, 60, 60], paras: [lp("", 24, { img: height * 15 }), lp("(a)", 21, { before: 40 })] }))]);
  return [new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: cw, alignment: AlignmentType.CENTER,
    rows: [new TableRow({ cantSplit: true, children: files.map((f, i) => new TableCell({
      width: { size: cw[i], type: WidthType.DXA }, borders: noBorders, verticalAlign: VerticalAlign.BOTTOM,
      margins: { left: 60, right: 60 },
      children: [
        new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [image(path.join(FIG, f), widths[i], { title: cap })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 40 },
          children: [new TextRun({ text: `(${"ab"[i]})`, font: FONT, size: 21, bold: true })] }),
      ] })) })],
  }), caption("FigCaption", cap)];
}

// ---------- call-outs ----------
const todo = (text) => new Paragraph({ style: "Body", children: [new TextRun({ text: "[TO DO] " + text, highlight: "yellow", bold: true })] });
function note(text) {
  ltable([[{ w: TEXT_W, pad: [110, 110, 200, 160], paras: [lp("Key finding:  " + text, 22, { line: 300, w: TEXT_W - 360 })] }]]);
  lpara("", 24, { after: 80 });
  return [new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W],
    rows: [new TableRow({ cantSplit: true, children: [new TableCell({
      width: { size: TEXT_W, type: WidthType.DXA },
      borders: { top: none, bottom: none, right: none, left: { style: BorderStyle.SINGLE, size: 36, color: ACCENT } },
      shading: { fill: NOTE, type: ShadingType.CLEAR, color: "auto" }, margins: { top: 110, bottom: 110, left: 200, right: 160 },
      children: [new Paragraph({ style: "TableText", spacing: { line: 300 }, children: [
        new TextRun({ text: "Key finding:  ", bold: true, color: ACCENT, size: 22 }), ...runs(text, { size: 22 })] })] })] })],
  }), new Paragraph({ spacing: { after: 80 }, children: [] })];
}
function glance() {
  const w = Math.floor(TEXT_W / C.GLANCE.length);
  ltable([C.GLANCE.map(([big, small]) => ({ w, pad: [160, 160, 100, 100],
    paras: [lp(big, 36, { after: 40, bold: true, extra: 110, w: w - 200 }), lp(small, 20, { before: 60, line: 260, w: w - 200 })] }))]);
  lpara("", 24, { after: 120 });
  const widths = C.GLANCE.map((_, i) => (i === C.GLANCE.length - 1 ? TEXT_W - w * (C.GLANCE.length - 1) : w));
  const white = { style: BorderStyle.SINGLE, size: 36, color: "FFFFFF" };
  return [new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ cantSplit: true, children: C.GLANCE.map(([big, small], i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA }, borders: { top: white, bottom: white, left: white, right: white },
      shading: { fill: LIGHT, type: ShadingType.CLEAR, color: "auto" }, margins: { top: 160, bottom: 160, left: 100, right: 100 },
      verticalAlign: VerticalAlign.CENTER,
      children: [
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, border: { bottom: line(ACCENT, 12) },
          children: [new TextRun({ text: big, font: FONT, size: 36, bold: true, color: NAVY })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, line: 260 },
          children: [new TextRun({ text: small, font: FONT, size: 20, color: GREY })] }),
      ] })) })],
  }), new Paragraph({ spacing: { after: 120 }, children: [] })];
}

function render(blocks) {
  const out = [];
  for (const b of blocks) {
    if (b.t === "h1") out.push(...heading1(b.text));
    else if (b.t === "h2") out.push(H2(b.text));
    else if (b.t === "h3") out.push(H3(b.text));
    else if (b.t === "p") out.push(P(b.text));
    else if (b.t === "ul") b.items.forEach((i) => out.push(bullet(i)));
    else if (b.t === "fig") out.push(...figure(b.file, b.caption, b.width));
    else if (b.t === "figrow") out.push(...figrow(b.files, b.height, b.caption));
    else if (b.t === "table") out.push(caption("TblCaption", b.caption), table(b.head, b.rows, b.widths), (lpara("", 24, { after: 120 }), new Paragraph({ spacing: { after: 120 }, children: [] })));
    else if (b.t === "note") out.push(...note(b.text));
    else if (b.t === "glance") out.push(...glance());
    else if (b.t === "todo") out.push(todo(b.text));
    else throw new Error("unknown block " + b.t);
  }
  return out;
}

// ---------- title page: everything inside one framed cell ----------
function titlePage() {
  // plain black title page in the usual university format, with the institute logo
  return [
    T("A Minor Project Report", 28, { italics: true, before: 120 }),
    T("on", 26, { italics: true, before: 60 }),
    T("SAMVAAD", 48, { bold: true, before: 240 }),
    T("Multilingual Speech & Sign Language Translation", 34, { bold: true, before: 80, after: 300 }),
    T("Submitted in partial fulfilment of the requirements for the award of the degree of", 24, { after: 120 }),
    T("BACHELOR OF TECHNOLOGY", 28, { bold: true }),
    T("in", 24, { before: 60, after: 60 }),
    T("ELECTRICAL ENGINEERING", 28, { bold: true, after: 300 }),
    T("Submitted by", 26, { italics: true, after: 100 }),
    ...C.TEAM.map(([n, r]) => T(`${n}   (${r})`, 26, { bold: true, after: 40 })),
    T("Under the guidance of", 26, { italics: true, before: 300, after: 80 }),
    T(C.GUIDE.name, 28, { bold: true }),
    T(`${C.GUIDE.desig}, Department of Electrical Engineering`, 24, { after: 240 }),
    (lpara("", 24, { after: 200, img: Math.round(110 * 417 / 375) * 15 }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [image(LOGO, 110, { title: "NIT Jalandhar logo" })] })),
    T("DEPARTMENT OF ELECTRICAL ENGINEERING", 26, { bold: true }),
    T("DR. B. R. AMBEDKAR NATIONAL INSTITUTE OF TECHNOLOGY", 26, { bold: true }),
    T("JALANDHAR \u2013 144008, PUNJAB (INDIA)", 26, { bold: true }),
    T("December 2026", 26, { before: 120 }),
  ];
}

const sign = (lines) => lines.map((t, i) => (lpara(t, 24, { line: 300, bold: i === 1 }), new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { after: 0, line: 300 },
  children: [new TextRun({ text: t, font: FONT, size: 24, bold: i === 1 })] })));
const teamNames = C.TEAM.map(([n, r]) => `${n} (${r})`);
const teamText = teamNames.slice(0, -1).join(", ") + " and " + teamNames[teamNames.length - 1];

// static contents table (Google Docs cannot fill Word's contents fields); page numbers come from pages.json,
// written by paginate.py from the layout log of the previous build
function contentsTable(rows) {
  const cw = fitWidths([7666, 1000]);
  const head = new TableRow({ tableHeader: true, children: ["", "Page"].map((h, j) => new TableCell({
    width: { size: cw[j], type: WidthType.DXA }, borders: { ...noBorders, bottom: line(NAVY, 8) },
    children: [new Paragraph({ alignment: j ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({ text: h, font: FONT, size: 22, bold: true, color: NAVY })] })] })) });
  const lrow = (text, level) => [{ w: cw[0], pad: [15, 15, 110, 110], paras: [lp(text, level === 1 ? 23 : 22,
    { before: level === 1 ? 60 : 0, line: 252, bold: level === 1, w: cw[0] - 220 - (level === 2 ? 440 : 0) })] },
    { w: cw[1], pad: [0, 0, 110, 110], paras: [lp("0", 22, { w: cw[1] - 220 })] }];
  ltable([[{ w: cw[0], pad: [0, 0, 110, 110], paras: [lp("Page", 22, { bold: true, extra: 80 })] }], ...rows.map(([t, l]) => lrow(t, l))], true);
  const missing = rows.filter(([t]) => PAGES[t] == null).map(([t]) => t);
  if (missing.length && Object.keys(PAGES).length) console.warn("no page number for:", missing.join(" | "));
  return new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: cw, rows: [head, ...rows.map(([text, level]) =>
    new TableRow({ cantSplit: true, children: [
      new TableCell({ width: { size: cw[0], type: WidthType.DXA }, borders: noBorders, margins: { top: 15, bottom: 15 },
        children: [new Paragraph({ indent: { left: level === 2 ? 440 : 0 }, spacing: { before: level === 1 ? 60 : 0, line: 252 },
          children: [new TextRun({ text, font: FONT, size: level === 1 ? 23 : 22, bold: level === 1 })] })] }),
      new TableCell({ width: { size: cw[1], type: WidthType.DXA }, verticalAlign: VerticalAlign.BOTTOM,
        borders: { ...noBorders, bottom: { style: BorderStyle.DOTTED, size: 4, color: GRID } },
        children: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: level === 1 ? 60 : 0, line: 252 },
          children: [new TextRun({ text: String(PAGES[text] ?? ""), font: FONT, size: 22, bold: level === 1 })] })] }),
    ] }))] });
}
function contentsRows() {
  const rows = [["Certificate", 1], ["Acknowledgements", 1], ["Abstract", 1], ["List of Abbreviations", 1]];
  for (const b of C.CHAPTERS) {
    if (b.t === "h1") rows.push([b.text.replace(/^CHAPTER (\d+): (.+)$/, (_, n, t) => `Chapter ${n}: ${titleCase(t)}`), 1]);
    else if (b.t === "h2") rows.push([b.text, 2]);
  }
  return rows.concat([["References", 1], ["Contribution of Each Team Member", 1], ["Appendix A: Plagiarism Report", 1]]);
}

// two signature blocks side by side (guide on the left, head of department on the right)
function signatures(blocks) {
  const cw = fitWidths([1, 1]);
  ltable([blocks.map((lines, j) => ({ w: cw[j], pad: [0, 0, 110, 110], paras: lines.map((t, i) => lp(t, 24, { line: 300, bold: i === 1, w: cw[j] - 220 })) }))]);
  return new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: cw, rows: [new TableRow({ cantSplit: true,
    children: blocks.map((lines, j) => new TableCell({ width: { size: cw[j], type: WidthType.DXA }, borders: noBorders,
      children: lines.map((t, i) => new Paragraph({ alignment: j ? AlignmentType.RIGHT : AlignmentType.LEFT, spacing: { after: 0, line: 300 },
        children: [new TextRun({ text: t, font: FONT, size: 24, bold: i === 1 })] })) })) })] });
}

function frontMatter() {
  const out = [];
  L({ k: "section" });
  lpara("", 24, { after: 200, img: Math.round(72 * 417 / 375) * 15 });
  out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [image(LOGO, 72, { title: "NIT Jalandhar logo" })] }));
  out.push(...heading1("CERTIFICATE"));
  out.push(P(`This is to certify that the minor project report entitled **“${C.PROJECT}”**, submitted by ${teamText} in partial fulfilment of the requirements for the award of the degree of Bachelor of Technology in Electrical Engineering at Dr. B. R. Ambedkar National Institute of Technology Jalandhar, is a record of bona fide work carried out by them under my supervision and guidance during the fifth semester (July–December 2026) of the academic session 2026–27.`));
  out.push(P("The matter presented in this report has not been submitted, in part or in full, for the award of any other degree or diploma to the best of my knowledge."));
  out.push(...blank(4));
  out.push(signatures([
    ["(Signature of the Guide)", C.GUIDE.name, C.GUIDE.desig, "Department of Electrical Engineering", "Dr. B. R. Ambedkar NIT Jalandhar"],
    ["(Signature of the HOD)", C.HOD.name, C.HOD.desig, "Department of Electrical Engineering", "Dr. B. R. Ambedkar NIT Jalandhar"],
  ]));
  out.push(...blank(2), P("Date: ____________"), P("Place: Jalandhar"));

  out.push(...heading1("ACKNOWLEDGEMENTS"));
  C.ACK.forEach((t) => out.push(P(t)));
  out.push(...blank(1));
  C.TEAM.forEach(([n]) => { lpara(n, 24, { line: 300, bold: true }); out.push(new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { line: 300 },
    children: [new TextRun({ text: n, font: FONT, size: 24, bold: true })] })); });

  out.push(...heading1("ABSTRACT"));
  C.ABSTRACT.forEach((t) => out.push(P(t)));
  lpara("Keywords: " + C.KEYWORDS, 24, { line: 360, before: 120, after: 120, extra: 110 });
  out.push(new Paragraph({ style: "Body", border: { top: line(GRID, 4) }, spacing: { before: 120 },
    children: [new TextRun({ text: "Keywords: ", bold: true, color: NAVY }), new TextRun({ text: C.KEYWORDS, italics: true })] }));

  lpara("Table of Contents", 40, { after: 360, bold: true, extra: 110, pb: true });
  out.push(new Paragraph({ style: "FrontTitle", pageBreakBefore: true, children: [new TextRun("Table of Contents")] }));
  out.push(contentsTable(contentsRows()));
  out.push(...heading1("LIST OF ABBREVIATIONS"));
  out.push(table(["Abbreviation", "Meaning"], C.ABBR, [2400, 6266]));
  return out;
}

function backMatter() {
  const out = [];
  out.push(...heading1("REFERENCES"));
  order.forEach((k, i) => { lpara(`[${i + 1}]  ` + C.REFS[k], 22, { line: 276, after: 100, w: TEXT_W - 600 });
    out.push(new Paragraph({ style: "Ref", children: [
    new TextRun({ text: `[${i + 1}]\t`, bold: true, color: NAVY }), ...runs(C.REFS[k])] })); });
  const unused = Object.keys(C.REFS).filter((k) => !order.includes(k));
  if (unused.length) console.warn("references never cited (left out):", unused.join(", "));

  out.push(...heading1("CONTRIBUTION OF EACH TEAM MEMBER"));
  out.push(P("The project was carried out jointly by the four members of the team. The main responsibilities of each member are listed below."));
  out.push(caption("TblCaption", CONTRIB_CAPTION));
  out.push(table(["Name", "Roll No.", "Contribution"], C.CONTRIB.map(([n, r, items]) => [n, r, items]), [2100, 1400, 5166]));
  out.push(...blank(1));
  const sw = fitWidths([1, 1, 1, 1]);
  ltable([[{ w: sw[0], pad: [0, 0, 0, 0], paras: [lp("", 24, { img: 900 })] }], [{ w: sw[0], pad: [0, 0, 80, 80], paras: [lp("Name", 22)] }]]);
  out.push(new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: sw, rows: [
    new TableRow({ height: { value: 900, rule: HeightRule.ATLEAST }, children: C.TEAM.map((_, j) => new TableCell({
      width: { size: sw[j], type: WidthType.DXA }, borders: noBorders, children: [] })) }),
    new TableRow({ children: C.TEAM.map(([n], j) => new TableCell({ width: { size: sw[j], type: WidthType.DXA },
      borders: { top: line("000000", 4), bottom: none, left: none, right: none }, margins: { left: 80, right: 80 },
      children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: n, font: FONT, size: 22, bold: true })] })] })) }),
  ] }));

  out.push(...heading1("APPENDIX A: PLAGIARISM REPORT"));
  out.push(P("The similarity report generated for this document by the plagiarism-detection software provided by the Institute is attached on the following page. The similarity index must be below 20 %."));
  return out;
}

// ---------- header / footer ----------
// department line and page number on separate centred lines, so they can never overlap (Google Docs handles
// right-aligned tab stops in footers unreliably)
const header = () => new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, border: { bottom: line(GRID, 4) },
  children: [new TextRun({ text: "SAMVAAD – Multilingual Speech & Sign Language Translation", font: FONT, size: 18, italics: true, color: GREY })] })] });
const footer = () => new Footer({ children: [
  new Paragraph({ alignment: AlignmentType.CENTER, border: { top: line(GRID, 4) }, spacing: { after: 20 }, children: [
    new TextRun({ text: "Department of Electrical Engineering, Dr. B. R. Ambedkar NIT Jalandhar", font: FONT, size: 18, color: GREY })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [
    new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20, bold: true, color: NAVY })] }),
] });
const page = (fmt) => ({
  size: { width: 11906, height: 16838 },
  margin: { top: 1440, bottom: 1300, left: 1800, right: 1440, header: 650, footer: 600 },
  ...(fmt ? { pageNumbers: { start: 1, formatType: fmt } } : {}),
});

L({ k: "section" }); firstInSection = true; const title = titlePage();
firstInSection = true; const front = frontMatter();
L({ k: "section" }); firstInSection = true; const main = render(C.CHAPTERS);
const back = backMatter(); // after main, so the citation order is final

const hstyle = (size, color, o = {}) => ({
  run: { font: FONT, size, bold: true, italics: !!o.italics, color },
  paragraph: { spacing: { before: o.before ?? 240, after: o.after ?? 120, line: 276 }, keepNext: true, keepLines: true,
    border: o.rule ? { bottom: line(o.rule, 12) } : undefined },
});

const doc = new Document({
  creator: C.TEAM.map((t) => t[0]).join(", "),
  title: C.PROJECT,
  description: "Minor project report, B.Tech Electrical Engineering, Dr. B. R. Ambedkar NIT Jalandhar",
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Body", quickFormat: true, ...hstyle(40, NAVY, { before: 0, after: 360, rule: NAVY }) },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Body", quickFormat: true, ...hstyle(28, NAVY, { before: 320, after: 120 }) },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Body", quickFormat: true, ...hstyle(24, BLUE, { before: 200, after: 100, italics: true }) },
      { id: "Body", name: "Body", basedOn: "Normal", quickFormat: true,
        run: { font: FONT, size: 24 }, paragraph: { alignment: AlignmentType.JUSTIFIED, spacing: { line: 360, after: 120 } } },
      { id: "TableText", name: "Table Text", basedOn: "Normal", run: { font: FONT, size: 21 }, paragraph: { spacing: { line: 264, after: 0 } } },
      { id: "FigCaption", name: "FigCaption", basedOn: "Normal", run: { font: FONT, size: 21, italics: false },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 40, after: 280 } } },
      { id: "TblCaption", name: "TblCaption", basedOn: "Normal", run: { font: FONT, size: 21 },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 220, after: 100 } } },
      { id: "FrontTitle", name: "Front Title", basedOn: "Normal", run: { font: FONT, size: 40, bold: true, color: NAVY },
        paragraph: { spacing: { after: 360 }, border: { bottom: line(NAVY, 12) } } },
      { id: "Ref", name: "Reference", basedOn: "Normal", run: { font: FONT, size: 22 },
        paragraph: { alignment: AlignmentType.LEFT, spacing: { line: 276, after: 100 }, indent: { left: 600, hanging: 600 },
          tabStops: [{ type: TabStopType.LEFT, position: 600 }] } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "▪", alignment: AlignmentType.LEFT,
    style: { run: { color: ACCENT }, paragraph: { indent: { left: 500, hanging: 300 } } } }] }] },
  sections: [
    { properties: { page: page() }, children: title },
    { properties: { page: page(NumberFormat.LOWER_ROMAN) }, footers: { default: footer() }, children: front },
    { properties: { page: page(NumberFormat.DECIMAL) }, headers: { default: header() }, footers: { default: footer() }, children: [...main, ...back] },
  ],
});

const out = path.join(HERE, "SAMVAAD_Minor_Project_Report.docx");
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(out, buf);
  fs.writeFileSync(path.join(HERE, "layout.json"), JSON.stringify({ pageH: 16838 - 1440 - 1300, items: LAYOUT }));
  const words = JSON.stringify(C.CHAPTERS).split(/\s+/).length;
  console.log("wrote", out, `(${(buf.length / 1024).toFixed(0)} KB, ~${words} words in chapters, ${order.length} references)`);
});
