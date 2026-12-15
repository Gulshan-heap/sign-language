// Builds report/SAMVAAD_Presentation.pptx (15 slides) from the report's numbers, figures and screenshots.
// Usage: NODE_PATH=<dir with pptxgenjs, react-icons, react, react-dom, sharp> node report/build_deck.js [skill_dir]
// Also writes report/deck_layout.json (every element's box and text) for an offline layout preview.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");

const HERE = __dirname;
const FIG = (f) => path.join(HERE, "figures", f);
const LOGO = path.join(HERE, "assets", "nitj_logo.png");
const SKILL = process.argv[2];

const THEME = {
  name: "SAMVAAD",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F2A", lt1: "FFFFFF", dk2: "1B2A4A", lt2: "EEF2F8",
    accent1: "F07A1A", accent2: "1B2A4A", accent3: "2F9E8F", accent4: "8A94A6", accent5: "E8B931", accent6: "5B6B8C",
    hlink: "2F6FD0", folHlink: "6A4CE2",
  },
};
const HEX = { navy: "1B2A4A", orange: "F07A1A", tint: "EEF2F8", grey: "5B6B8C", muted: "8A94A6", ink: "1B1F2A", white: "FFFFFF", softNavy: "2A3B60" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "SAMVAAD – Multilingual Speech & Sign Language Translation";
pres.author = "Anand Ram, Animesh Raj, Ansh Kharbanda, Gulshan Kumar";
pres.subject = "Minor project, B.Tech Electrical Engineering, Dr. B. R. Ambedkar NIT Jalandhar";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layout log for the offline preview ----------
const LOG = [];
let slideNo = 0;
const log = (e) => LOG.push({ slide: slideNo, ...e });

// ---------- layouts ----------
const TITLE_BOX = { x: 0.5, y: 0.3, w: 8.1, h: 0.75 };
pres.defineSlideMaster({
  title: "Content",
  background: { color: C.background1 },
  objects: [
    { image: { path: LOGO, x: 9.0, y: 0.25, w: 0.5, h: 0.556, altText: "NIT Jalandhar logo" } },
    { text: { text: "SAMVAAD  ·  Minor Project  ·  Department of Electrical Engineering, Dr. B. R. Ambedkar NIT Jalandhar",
      options: { x: 0.5, y: 5.22, w: 7.6, h: 0.28, fontSize: 9, color: C.text2, margin: 0, isTextBox: true } } },
    { placeholder: { options: { name: "title", type: "title", ...TITLE_BOX, fontSize: 30, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});
pres.defineSlideMaster({ title: "Dark", background: { color: C.text2 }, objects: [] });

const SECTION = {};
function addSlide(masterName, section, title) {
  if (!SECTION[section]) { pres.addSection({ title: section }); SECTION[section] = true; }
  slideNo += 1;
  const s = pres.addSlide({ masterName, sectionTitle: section });
  if (masterName === "Content") {
    log({ kind: "image", ...{ x: 9.0, y: 0.25, w: 0.5, h: 0.556 }, file: LOGO });
    log({ kind: "text", x: 0.5, y: 5.22, w: 7.6, h: 0.28, margin: 0, paras: [{ text: "SAMVAAD  ·  Minor Project  ·  Department of Electrical Engineering, Dr. B. R. Ambedkar NIT Jalandhar", size: 9, color: HEX.navy }] });
    if (title) {
      s.addText(title, { placeholder: "title" });
      log({ kind: "text", ...TITLE_BOX, margin: 0, valign: "middle", paras: [{ text: title, size: 30, bold: true, color: HEX.navy }] });
    }
  }
  return s;
}

// ---------- drawing helpers (every call also logged) ----------
// paras: [{ text, size, bold, italic, color(hex for log) / scheme(for pptx), bullet, after, align }]
function text(s, paras, o) {
  const runs = paras.map((p, i) => ({
    text: p.text,
    options: {
      fontSize: p.size, bold: !!p.bold, italic: !!p.italic, color: p.scheme ?? p.color ?? C.text1,
      bullet: p.bullet ? { indent: 14 } : undefined, paraSpaceAfter: p.after ?? 0, align: p.align ?? o.align ?? "left",
      breakLine: i < paras.length - 1,
    },
  }));
  s.addText(runs, { x: o.x, y: o.y, w: o.w, h: o.h, margin: o.margin ?? 0, valign: o.valign ?? "top", isTextBox: true,
    fill: o.fill ? { color: o.fill } : undefined, objectName: o.name, lineSpacingMultiple: o.lsm });
  log({ kind: "text", x: o.x, y: o.y, w: o.w, h: o.h, margin: o.margin ?? 0, valign: o.valign ?? "top", fill: o.fillHex,
    paras: paras.map((p) => ({ text: p.text, size: p.size, bold: !!p.bold, italic: !!p.italic, color: p.hex ?? HEX.ink, bullet: !!p.bullet, after: p.after ?? 0, align: p.align ?? o.align ?? "left" })) });
}
function box(s, o) {
  s.addShape(o.round ? pres.shapes.ROUNDED_RECTANGLE : pres.shapes.RECTANGLE, {
    x: o.x, y: o.y, w: o.w, h: o.h, fill: { color: o.fill }, line: o.line ? { color: o.line, width: 1 } : { type: "none" },
    rectRadius: o.round ? 0.12 : undefined, objectName: o.name,
    shadow: o.shadow ? { type: "outer", color: "000000", opacity: 0.12, blur: 6, offset: 2, angle: 90 } : undefined,
  });
  log({ kind: "shape", x: o.x, y: o.y, w: o.w, h: o.h, fill: o.fillHex, line: o.line ? "C9D1DE" : null, round: !!o.round });
}
function circle(s, o) {
  s.addShape(pres.shapes.OVAL, { x: o.x, y: o.y, w: o.d, h: o.d, fill: { color: o.fill }, line: { type: "none" }, objectName: o.name });
  log({ kind: "oval", x: o.x, y: o.y, w: o.d, h: o.d, fill: o.fillHex });
}
const pngSize = (f) => { const b = fs.readFileSync(f); return [b.readUInt32BE(16), b.readUInt32BE(20)]; };
function picture(s, file, o) {
  const [pw, ph] = pngSize(file);
  let { x, y, w, h } = o;
  if (w && !h) h = (w * ph) / pw;
  if (h && !w) w = (h * pw) / ph;
  s.addImage({ path: file, x, y, w, h, altText: o.alt, objectName: o.name });
  log({ kind: "image", x, y, w, h, file });
  return { x, y, w, h };
}
const ICONS = {};
async function iconData(name, hex) {
  const key = name + hex;
  if (!ICONS[key]) {
    const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + hex, size: 256 }));
    ICONS[key] = "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
  }
  return ICONS[key];
}
async function iconCircle(s, name, x, y, d, { fill = C.accent1, fillHex = HEX.orange, color = "FFFFFF" } = {}) {
  circle(s, { x, y, d, fill, fillHex, name: `icon bg ${name}` });
  const pad = d * 0.24;
  s.addImage({ data: await iconData(name, color), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, altText: name, objectName: `icon ${name}` });
  log({ kind: "icon", x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, color });
}
const chartBase = {
  catAxisLabelColor: "5B6B8C", valAxisLabelColor: "5B6B8C", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  valGridLine: { color: "E3E8F0", size: 0.75 }, catGridLine: { style: "none" }, catAxisLineShow: true, valAxisLineShow: false,
  showValue: true, dataLabelFontSize: 9, dataLabelColor: "1B1F2A", dataLabelPosition: "outEnd",
  showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: "1B1F2A", barGapWidthPct: 60,
};
function chart(s, type, data, o) {
  s.addChart(type, data, { ...chartBase, ...o, objectName: o.name });
  log({ kind: "chart", x: o.x, y: o.y, w: o.w, h: o.h, title: o.name });
}

// ---------- slides ----------
async function build() {
  // 1. Title ---------------------------------------------------------------
  let s = addSlide("Dark", "Introduction");
  log({ kind: "shape", x: 0, y: 0, w: 10, h: 5.625, fill: HEX.navy });
  box(s, { x: 7.05, y: 1.15, w: 2.4, h: 2.55, fill: C.background1, fillHex: HEX.white, round: true, name: "logo frame" });
  picture(s, LOGO, { x: 7.35, y: 1.38, h: 2.1, alt: "NIT Jalandhar logo", name: "logo" });
  text(s, [{ text: "SAMVAAD", size: 54, bold: true, scheme: C.background1, hex: HEX.white }], { x: 0.6, y: 0.95, w: 6.2, h: 0.95, name: "title" });
  text(s, [{ text: "Multilingual Speech & Sign Language Translation", size: 22, bold: true, scheme: C.accent1, hex: HEX.orange }], { x: 0.6, y: 1.9, w: 6.3, h: 0.5, name: "subtitle" });
  text(s, [{ text: "Real-time translation between 11 spoken languages, text, and Indian & American Sign Language", size: 15, scheme: C.background2, hex: HEX.tint }], { x: 0.6, y: 2.5, w: 6.0, h: 0.6, name: "tagline" });
  text(s, [
    { text: "Anand Ram (24126003)   ·   Animesh Raj (24126004)", size: 13, bold: true, scheme: C.background1, hex: HEX.white, after: 2 },
    { text: "Ansh Kharbanda (24126008)   ·   Gulshan Kumar (24126011)", size: 13, bold: true, scheme: C.background1, hex: HEX.white, after: 8 },
    { text: "Guide: Dr. Bhukya Nageswar Rao, Assistant Professor", size: 13, scheme: C.background2, hex: HEX.tint, after: 2 },
    { text: "Department of Electrical Engineering, Dr. B. R. Ambedkar NIT Jalandhar  ·  Minor Project 2026–27", size: 11, scheme: C.accent4, hex: HEX.muted },
  ], { x: 0.6, y: 3.55, w: 6.3, h: 1.45, name: "team" });
  s.addNotes("Introduce the team and the project. SAMVAAD means 'dialogue': one web app that translates between speech in 11 languages, text, and sign language (ISL and ASL), in real time.");

  // 2. Problem -------------------------------------------------------------
  s = addSlide("Content", "Introduction", "Two communication gaps in India");
  const stats = [
    ["22", "languages in the Eighth Schedule of the Constitution, and hundreds of mother tongues", "FaLanguage"],
    ["≈ 5 million", "Indians with a hearing disability (Census 2011); many use Indian Sign Language", "FaHandsAslInterpreting"],
    ["1.5 billion", "people worldwide live with some degree of hearing loss (WHO, 2021)", "FaEarListen"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.5 + i * 3.05;
    box(s, { x, y: 1.3, w: 2.8, h: 2.55, fill: C.background2, fillHex: HEX.tint, round: true, name: `stat card ${i + 1}` });
    await iconCircle(s, stats[i][2], x + 0.25, 1.5, 0.6);
    text(s, [{ text: stats[i][0], size: 30, bold: true, scheme: C.text2, hex: HEX.navy }], { x: x + 0.25, y: 2.2, w: 2.35, h: 0.6, name: `stat ${i + 1}` });
    text(s, [{ text: stats[i][1], size: 13, scheme: C.text1, hex: HEX.ink }], { x: x + 0.25, y: 2.85, w: 2.35, h: 0.9, name: `stat label ${i + 1}` });
  }
  text(s, [{ text: "No everyday tool lets a deaf ISL signer and a Tamil-only speaker talk to each other – SAMVAAD connects speech, text and sign language in one app.", size: 16, bold: true, scheme: C.text2, hex: HEX.navy }],
    { x: 0.5, y: 4.1, w: 8.9, h: 0.8, valign: "middle", name: "problem statement" });
  s.addNotes("Two barriers: between speakers of different Indian languages, and between hearing and deaf people. Interpreters are rare, and existing apps translate one language pair at a time and do not handle sign language.");

  // 3. What it does --------------------------------------------------------
  s = addSlide("Content", "Introduction", "What SAMVAAD does");
  const feats = [
    ["FaMicrophone", "Speech ↔ speech", "Speak in one of 11 languages and hear the translation in another, with subtitles and romanization"],
    ["FaHands", "Sign → speech", "Signs from an ordinary webcam (ISL 263 words, ASL 250 words + A–Z) are recognised and spoken in any language"],
    ["FaPersonChalkboard", "Speech → sign", "Speech or text in any language is shown as an ISL or ASL sign animation"],
    ["FaUsers", "Conversation rooms", "Several phones join one room by QR code; everyone hears the others in their own language"],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.5 + (i % 2) * 4.55, y = 1.25 + Math.floor(i / 2) * 1.95;
    box(s, { x, y, w: 4.35, h: 1.75, fill: C.background2, fillHex: HEX.tint, round: true, name: `feature card ${i + 1}` });
    await iconCircle(s, feats[i][0], x + 0.25, y + 0.3, 0.7);
    text(s, [{ text: feats[i][1], size: 18, bold: true, scheme: C.text2, hex: HEX.navy, after: 4 },
      { text: feats[i][2], size: 13, scheme: C.text1, hex: HEX.ink }], { x: x + 1.15, y: y + 0.22, w: 3.0, h: 1.35, name: `feature ${i + 1}` });
  }
  s.addNotes("Four capabilities in one web app that runs on a laptop and is used from any phone browser.");

  // 4. Architecture --------------------------------------------------------
  s = addSlide("Content", "System", "System architecture");
  picture(s, FIG("f01_architecture.png"), { x: 0.4, y: 1.2, w: 6.2, alt: "Architecture: speech, text and camera inputs, processing on the SAMVAAD server, outputs as speech, text, sign animation and room members", name: "architecture" });
  const arch = [
    ["FaLayerGroup", "Swappable services", "Each stage has a common interface; providers are routed and fall back automatically"],
    ["FaMicrochip", "Signs on the CPU", "Hand and pose keypoints + a small Transformer: no GPU, no video stored"],
    ["FaGaugeHigh", "Measured by design", "The live app and all 9 benchmarks run the same pipeline"],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.25 + i * 1.3;
    await iconCircle(s, arch[i][0], 6.85, y, 0.5);
    text(s, [{ text: arch[i][1], size: 14, bold: true, scheme: C.text2, hex: HEX.navy, after: 2 }, { text: arch[i][2], size: 12, scheme: C.text1, hex: HEX.ink }],
      { x: 7.45, y: y - 0.05, w: 2.1, h: 1.2, name: `architecture point ${i + 1}` });
  }
  s.addNotes("Three inputs become text in the source language, pass through one translation stage, and come out as speech, text, sign animation or room messages. Speech services run in the cloud; sign recognition runs locally on the CPU.");

  // 5. Speech pipeline -----------------------------------------------------
  s = addSlide("Content", "System", "Speech translation pipeline");
  const steps = [
    ["FaWaveSquare", "Voice activity", "Silero VAD closes a sentence after an 800 ms pause"],
    ["FaMicrophoneLines", "Recognition", "Sarvam Saaras, Groq Whisper as fallback"],
    ["FaLanguage", "Translation", "Sarvam-Translate + 3 fallbacks (Mayura, Google, MyMemory)"],
    ["FaVolumeHigh", "Speech output", "Edge neural voices / Sarvam Bulbul, streamed in chunks"],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.5 + i * 2.27;
    box(s, { x, y: 1.3, w: 2.0, h: 2.05, fill: C.background2, fillHex: HEX.tint, round: true, name: `step card ${i + 1}` });
    await iconCircle(s, steps[i][0], x + 0.7, 1.45, 0.6);
    text(s, [{ text: steps[i][1], size: 15, bold: true, scheme: C.text2, hex: HEX.navy, align: "center", after: 3 }, { text: steps[i][2], size: 12, scheme: C.text1, hex: HEX.ink, align: "center" }],
      { x: x + 0.12, y: 2.15, w: 1.76, h: 1.15, name: `step ${i + 1}` });
    if (i < 3) {
      s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.03, y: 2.18, w: 0.21, h: 0.3, fill: { color: C.accent1 }, line: { type: "none" }, objectName: `arrow ${i + 1}` });
      log({ kind: "shape", x: x + 2.03, y: 2.18, w: 0.21, h: 0.3, fill: HEX.orange });
    }
  }
  const pts = [
    ["Routing from measurements", "Each language is sent to the provider that measured best (slide 10)."],
    ["Automatic fallback", "With the main key broken on purpose, the app still translated and spoke."],
    ["Streaming speech", "The first translated audio plays about 0.9 s after the text appears."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.5 + i * 3.03;
    text(s, [{ text: pts[i][0], size: 14, bold: true, scheme: C.accent1, hex: HEX.orange, after: 2 }, { text: pts[i][1], size: 13, scheme: C.text1, hex: HEX.ink }],
      { x, y: 3.6, w: 2.8, h: 1.3, name: `pipeline point ${i + 1}` });
  }
  s.addNotes("Audio streams from the browser over a WebSocket. VAD finds the end of a sentence; then one cloud call each for recognition, translation and speech. Every call is retried and falls back to the next provider if it fails.");

  // 6. Sign model ----------------------------------------------------------
  s = addSlide("Content", "System", "Sign language recognition");
  picture(s, FIG("f02_sign_pipeline.png"), { x: 0.5, y: 1.0, w: 9.0, alt: "Sign pipeline: camera frame, MediaPipe landmarks, 67 keypoints, segmenter, resample to 32 frames, Transformer, top-3 words", name: "sign pipeline" });
  const sm = [["67", "keypoints per frame (pose + both hands)"], ["32", "frames per sign after resampling"], ["0.47 M", "Transformer parameters (1.9 MB)"], ["CPU", "real time, NumPy at run time"]];
  for (let i = 0; i < 4; i++) {
    const x = 0.5 + i * 2.27;
    box(s, { x, y: 3.95, w: 2.05, h: 0.9, fill: C.background2, fillHex: HEX.tint, round: true, name: `model stat card ${i + 1}` });
    text(s, [{ text: sm[i][0], size: 20, bold: true, scheme: C.accent1, hex: HEX.orange, align: "center" }, { text: sm[i][1], size: 11, scheme: C.text1, hex: HEX.ink, align: "center" }],
      { x: x + 0.08, y: 3.98, w: 1.89, h: 0.84, valign: "middle", name: `model stat ${i + 1}` });
  }
  s.addNotes("MediaPipe gives 67 body and hand points per frame. A segmenter cuts the stream into signs; each is resampled to 32 frames, normalised to the shoulders, and classified by a 3-layer Transformer. Trained in PyTorch on Kaggle, run in NumPy so the server needs no PyTorch.");

  // 7. Sign results --------------------------------------------------------
  s = addSlide("Content", "System", "Sign recognition results");
  chart(s, pres.charts.BAR, [
    { name: "Top-1", labels: ["ISL 263", "ISL 51 (v1)", "ASL 250", "ASL 23 (v1)"], values: [93.1, 94.6, 73.1, 86.3] },
    { name: "Top-3", labels: ["ISL 263", "ISL 51 (v1)", "ASL 250", "ASL 23 (v1)"], values: [98.0, 99.4, 88.7, 95.4] },
  ], { x: 0.4, y: 1.15, w: 4.9, h: 3.4, barDir: "col", chartColors: ["1B2A4A", "F07A1A"], valAxisMinVal: 0, valAxisMaxVal: 100,
    valAxisLabelFormatCode: "0", dataLabelFormatCode: "0.0", showTitle: true, title: "Test accuracy on held-out clips (%)", titleFontSize: 13, titleColor: "1B1F2A", name: "sign accuracy chart" });
  picture(s, FIG("s03_sign_dashboard.png"), { x: 5.55, y: 1.2, w: 3.95, alt: "Live sign dashboard with hand and pose landmarks over the webcam image", name: "dashboard" });
  text(s, [{ text: "Bigger vocabularies, small cost", size: 16, bold: true, scheme: C.text2, hex: HEX.navy, after: 3 },
    { text: "ISL: 51 → 263 signs cost only 1.5 points. ASL: all 250 signs, 73.1 % top-1 on signers never seen in training.", size: 13, scheme: C.text1, hex: HEX.ink }],
    { x: 5.55, y: 3.2, w: 3.95, h: 1.35, name: "sign result" });
  text(s, [{ text: "Held-out dataset clips; accuracy on a personal webcam is lower.", size: 10, italic: true, scheme: C.accent6, hex: HEX.grey }], { x: 0.5, y: 4.7, w: 8.9, h: 0.3, name: "sign caveat" });
  s.addNotes("ISL model trained on the full INCLUDE dataset (263 signs, 691 test clips). ASL model on all 250 Google ISLR signs, tested on signers not seen in training (3,843 clips): 73.1 % top-1, 88.7 % top-3; the first 23-sign version reached 86.3 %. Top-3 matters because the app shows three suggestions the user can tap.");

  // 8. Speech to sign ------------------------------------------------------
  s = addSlide("Content", "System", "Speech to sign language");
  picture(s, FIG("s04_speech_to_sign.png"), { x: 0.5, y: 1.15, h: 3.85, alt: "Speech to sign tab playing an ISL skeleton animation for 'good morning'", name: "speech to sign screenshot" });
  const s2s = [
    ["Any language → English", "the sign vocabulary is English words"],
    ["Smart matching", "phrases first, then synonyms, then singular forms"],
    ["Keypoint animation", "skeleton drawn from recorded clips, small enough for phones"],
    ["Add your own signs", "record 3 s on the webcam; only keypoints are kept"],
  ];
  for (let i = 0; i < 4; i++) {
    text(s, [{ text: s2s[i][0], size: 14, bold: true, scheme: C.text2, hex: HEX.navy, after: 1 }, { text: s2s[i][1], size: 13, scheme: C.text1, hex: HEX.ink }],
      { x: 6.15, y: 1.2 + i * 0.95, w: 3.35, h: 0.85, name: `speech to sign point ${i + 1}` });
  }
  s.addNotes("The reverse direction: text or speech is translated to English, matched to the sign library, and played as an animated skeleton. Users can record a sign to add or replace it.");

  // 9. App screens ---------------------------------------------------------
  s = addSlide("Content", "System", "The app in action");
  const a = picture(s, FIG("s01_speech_tab.png"), { x: 0.5, y: 1.15, w: 4.75, alt: "Speech tab translating English to Hindi", name: "speech tab" });
  text(s, [{ text: "Laptop: English → Hindi with romanization and timing", size: 11, scheme: C.accent6, hex: HEX.grey }], { x: 0.5, y: a.y + a.h + 0.06, w: 4.75, h: 0.3, name: "speech tab caption" });
  const ph = picture(s, FIG("s02_phone.png"), { x: 5.5, y: 1.15, h: 3.7, alt: "Phone layout translating English to Tamil", name: "phone" });
  text(s, [{ text: "Phone: English → Tamil", size: 11, scheme: C.accent6, hex: HEX.grey }], { x: 5.2, y: 4.88, w: 2.2, h: 0.28, align: "center", name: "phone caption" });
  const rm = picture(s, FIG("s05_room.png"), { x: 7.35, y: 1.15, w: 2.15, alt: "Conversation room with QR code", name: "room" });
  text(s, [{ text: "Room with QR join", size: 11, scheme: C.accent6, hex: HEX.grey, after: 8 },
    { text: "One page, five tabs; works in any phone browser with no app to install", size: 13, scheme: C.text1, hex: HEX.ink, after: 6 },
    { text: "Shared over Wi-Fi or the Internet, protected by an access key", size: 13, scheme: C.text1, hex: HEX.ink }],
    { x: 7.35, y: rm.y + rm.h + 0.06, w: 2.15, h: 2.85, name: "app notes" });
  s.addNotes("Screens captured from the running system. The same page adapts to phones with a bottom tab bar. Rooms are joined by link or QR code.");

  // 10. ASR comparison -----------------------------------------------------
  s = addSlide("Content", "Results", "Speech recognition: which model?");
  const langs = ["English", "Hindi", "Punjabi", "Bengali", "Tamil", "Telugu", "Marathi"];
  chart(s, pres.charts.BAR, [
    { name: "Sarvam Saaras", labels: langs, values: [5.2, 4.5, 11.6, 10.8, 15.6, 10.3, 17.1] },
    { name: "Groq Whisper", labels: langs, values: [4.5, 28.4, 91.8, 84.0, 64.2, 68.3, 82.6] },
  ], { x: 0.4, y: 1.15, w: 6.0, h: 3.75, barDir: "col", chartColors: ["F07A1A", "8A94A6"], valAxisMinVal: 0, valAxisMaxVal: 100,
    valAxisLabelFormatCode: "0", dataLabelFormatCode: "0", showTitle: true, title: "Word error rate (%), same 8 FLEURS clips per language – lower is better", titleFontSize: 12, titleColor: "1B1F2A", name: "asr chart" });
  box(s, { x: 6.7, y: 1.25, w: 2.8, h: 3.6, fill: C.background2, fillHex: HEX.tint, round: true, name: "asr callout card" });
  text(s, [
    { text: "4–8×", size: 40, bold: true, scheme: C.accent1, hex: HEX.orange },
    { text: "fewer word errors on Indian languages with Saaras", size: 13, scheme: C.text1, hex: HEX.ink, after: 10 },
    { text: "0.36 s vs 2.3 s", size: 22, bold: true, scheme: C.text2, hex: HEX.navy },
    { text: "per English sentence", size: 13, scheme: C.text1, hex: HEX.ink, after: 10 },
    { text: "Decision: route all recognition to Saaras, keep Whisper as fallback", size: 13, bold: true, scheme: C.text2, hex: HEX.navy },
  ], { x: 6.95, y: 1.4, w: 2.35, h: 3.35, name: "asr callout" });
  s.addNotes("Experiment E2b: both recognisers on identical clean FLEURS clips. Whisper is fine on English but fails on Punjabi, Bengali and Marathi. This measurement decided the routing used by the app.");

  // 11. Translation & TTS --------------------------------------------------
  s = addSlide("Content", "Results", "Translation and speech quality");
  const mt = ["Hindi", "Punjabi", "Bengali", "Tamil", "Telugu", "Marathi"];
  chart(s, pres.charts.BAR, [
    { name: "English → language", labels: mt, values: [67.5, 58.6, 44.6, 54.5, 60.8, 52.0] },
    { name: "Language → English", labels: mt, values: [59.8, 57.4, 52.1, 52.9, 48.6, 55.1] },
  ], { x: 0.4, y: 1.15, w: 6.0, h: 3.75, barDir: "col", chartColors: ["1B2A4A", "F07A1A"], valAxisMinVal: 0, valAxisMaxVal: 80,
    valAxisLabelFormatCode: "0", dataLabelFormatCode: "0", showTitle: true, title: "Translation quality, chrF++ on FLORES sentences – higher is better", titleFontSize: 12, titleColor: "1B1F2A", name: "mt chart" });
  const q = [["0.7–0.9 s", "median translation time per sentence"], ["6–13 %", "round-trip WER: synthesized speech is intelligible"], ["≤ 7.4 %", "recognition WER down to 5 dB SNR noise"]];
  for (let i = 0; i < 3; i++) {
    const y = 1.25 + i * 1.22;
    box(s, { x: 6.7, y, w: 2.8, h: 1.08, fill: C.background2, fillHex: HEX.tint, round: true, name: `quality card ${i + 1}` });
    text(s, [{ text: q[i][0], size: 22, bold: true, scheme: C.accent1, hex: HEX.orange }, { text: q[i][1], size: 12, scheme: C.text1, hex: HEX.ink }],
      { x: 6.9, y: y + 0.08, w: 2.45, h: 0.95, valign: "middle", name: `quality stat ${i + 1}` });
  }
  s.addNotes("chrF++ is the main metric for Indian languages. Best: English to Hindi, 67.5. Synthesized speech was transcribed back by the recogniser to check it is understandable. Noise experiment: still under 7.4 percent WER at 5 dB SNR.");

  // 12. Latency, robustness and scale -------------------------------------
  s = addSlide("Content", "Results", "Latency, robustness and scale");
  const tiles = [
    ["FaBolt", "≈ 0.9 s", "to the first translated audio with streaming, instead of waiting 2–4.8 s for the whole clip"],
    ["FaHourglassHalf", "800 ms", "end-of-speech pause: 0–20 % of sentences split, against 10–30 % at 600 ms"],
    ["FaPhone", "≈ 4 % WER", "through a 300–3400 Hz telephone band, the same as clean audio"],
    ["FaUsers", "5 speakers", "at once: 100 % success, median 5.8 s end to end"],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.5 + (i % 2) * 4.55, y = 1.25 + Math.floor(i / 2) * 1.95;
    box(s, { x, y, w: 4.35, h: 1.75, fill: C.background2, fillHex: HEX.tint, round: true, name: `latency card ${i + 1}` });
    await iconCircle(s, tiles[i][0], x + 0.25, y + 0.3, 0.7, { fill: C.text2, fillHex: HEX.navy });
    text(s, [{ text: tiles[i][1], size: 26, bold: true, scheme: C.accent1, hex: HEX.orange, after: 2 }, { text: tiles[i][2], size: 13, scheme: C.text1, hex: HEX.ink }],
      { x: x + 1.15, y: y + 0.2, w: 3.0, h: 1.4, name: `latency stat ${i + 1}` });
  }
  s.addNotes("Speech synthesis was the slowest stage, so we stream it. The VAD pause was chosen from experiment E7. Concurrency test E9 with 1, 3 and 5 simultaneous sessions.");

  // 13. Challenges ---------------------------------------------------------
  s = addSlide("Content", "Wrap-up", "Problems we found and fixed");
  const ch = [
    ["FaStopwatch", "Rate limits inflated latency", "retries are now counted and excluded from statistics"],
    ["FaCopy", "Duplicate sentences in FLEURS", "one recording per sentence in every sample"],
    ["FaWaveSquare", "Aliasing in the telephone simulation", "caught by a unit test, replaced by a band-pass filter"],
    ["FaPlug", "Blocked endpoint and small free quotas", "fallback chain and resumable benchmark scripts"],
    ["FaMemory", "Few ISL clips, little server memory", "augmentation, and a NumPy model that saves 175 MB"],
  ];
  for (let i = 0; i < 5; i++) {
    const y = 1.2 + i * 0.78;
    await iconCircle(s, ch[i][0], 0.5, y + 0.06, 0.5, { fill: C.text2, fillHex: HEX.navy });
    text(s, [{ text: ch[i][1], size: 15, bold: true, scheme: C.text2, hex: HEX.navy }], { x: 1.2, y, w: 3.9, h: 0.62, valign: "middle", name: `problem ${i + 1}` });
    s.addShape(pres.shapes.RIGHT_ARROW, { x: 5.15, y: y + 0.21, w: 0.3, h: 0.2, fill: { color: C.accent1 }, line: { type: "none" }, objectName: `fix arrow ${i + 1}` });
    log({ kind: "shape", x: 5.15, y: y + 0.21, w: 0.3, h: 0.2, fill: HEX.orange });
    text(s, [{ text: ch[i][2], size: 14, scheme: C.text1, hex: HEX.ink }], { x: 5.6, y, w: 3.9, h: 0.62, valign: "middle", name: `fix ${i + 1}` });
  }
  s.addNotes("Measuring the system carefully exposed errors in our own evaluation. Each would have produced misleading numbers. Every fix has a unit test.");

  // 14. Team ---------------------------------------------------------------
  s = addSlide("Content", "Wrap-up", "Team contributions");
  const team = [
    ["AR", "Anand Ram", "24126003", ["Latency simulation runs", "Model comparison and selection by response time"]],
    ["AR", "Animesh Raj", "24126004", ["Latency simulation runs", "Trained the ASL word model"]],
    ["AK", "Ansh Kharbanda", "24126008", ["Web interface", "Sign-language module"]],
    ["GK", "Gulshan Kumar", "24126011", ["System workflow and architecture", "Web interface and sign module", "Trained the ISL word model"]],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.5 + i * 2.27;
    box(s, { x, y: 1.25, w: 2.07, h: 3.75, fill: C.background2, fillHex: HEX.tint, round: true, name: `member card ${i + 1}` });
    circle(s, { x: x + 0.63, y: 1.45, d: 0.8, fill: C.accent1, fillHex: HEX.orange, name: `initials bg ${i + 1}` });
    text(s, [{ text: team[i][0], size: 20, bold: true, scheme: C.background1, hex: HEX.white, align: "center" }], { x: x + 0.63, y: 1.45, w: 0.8, h: 0.8, valign: "middle", name: `initials ${i + 1}` });
    text(s, [{ text: team[i][1], size: 15, bold: true, scheme: C.text2, hex: HEX.navy, align: "center" }, { text: team[i][2], size: 11, scheme: C.accent6, hex: HEX.grey, align: "center" }],
      { x: x + 0.1, y: 2.35, w: 1.87, h: 0.65, name: `member ${i + 1}` });
    text(s, team[i][3].map((t) => ({ text: t, size: 12, scheme: C.text1, hex: HEX.ink, bullet: true, after: 4 })), { x: x + 0.15, y: 3.1, w: 1.8, h: 1.8, name: `member work ${i + 1}` });
  }
  s.addNotes("Anand and Animesh: benchmark runs and model selection; Animesh also trained the ASL model. Ansh and Gulshan: web interface and sign-language module; Gulshan also designed the overall workflow and trained the ISL model.");

  // 15. Conclusion ---------------------------------------------------------
  s = addSlide("Dark", "Wrap-up");
  log({ kind: "shape", x: 0, y: 0, w: 10, h: 5.625, fill: HEX.navy });
  text(s, [{ text: "Conclusion and future scope", size: 30, bold: true, scheme: C.background1, hex: HEX.white }], { x: 0.6, y: 0.4, w: 8.8, h: 0.7, name: "closing title" });
  box(s, { x: 0.6, y: 1.35, w: 4.25, h: 2.55, fill: C.accent6, fillHex: "5B6B8C", round: true, name: "conclusion card" });
  text(s, [
    { text: "What we built", size: 16, bold: true, scheme: C.accent1, hex: HEX.orange, after: 6 },
    { text: "One app connecting speech in 11 languages, text, ISL and ASL", size: 14, scheme: C.background1, hex: HEX.white, bullet: true, after: 5 },
    { text: "263-sign ISL recogniser: 93.1 % top-1, real time on a CPU", size: 14, scheme: C.background1, hex: HEX.white, bullet: true, after: 5 },
    { text: "Every design choice backed by 9 reproducible experiments", size: 14, scheme: C.background1, hex: HEX.white, bullet: true },
  ], { x: 0.85, y: 1.5, w: 3.8, h: 2.3, name: "conclusion" });
  box(s, { x: 5.15, y: 1.35, w: 4.25, h: 2.55, fill: C.accent6, fillHex: "5B6B8C", round: true, name: "future card" });
  text(s, [
    { text: "Next steps", size: 16, bold: true, scheme: C.accent1, hex: HEX.orange, after: 6 },
    { text: "Offline mode with open-source models (faster-whisper, IndicTrans2)", size: 14, scheme: C.background1, hex: HEX.white, bullet: true, after: 5 },
    { text: "Continuous signing and ISL grammar, not only single words", size: 14, scheme: C.background1, hex: HEX.white, bullet: true, after: 5 },
    { text: "Live captions while speaking; a 3D signing avatar", size: 14, scheme: C.background1, hex: HEX.white, bullet: true },
  ], { x: 5.4, y: 1.5, w: 3.8, h: 2.3, name: "future" });
  text(s, [{ text: "Thank you  –  questions welcome", size: 20, bold: true, scheme: C.background1, hex: HEX.white, align: "center" }], { x: 0.6, y: 4.2, w: 8.8, h: 0.6, valign: "middle", name: "thanks" });
  s.addNotes("Summarise: an integrated, measured system on inexpensive hardware. Future work: offline models, continuous sign language, streaming captions, avatar. Invite questions; offer a live demo.");

  const out = path.join(HERE, "SAMVAAD_Presentation.pptx");
  await pres.writeFile({ fileName: out });
  if (SKILL) {
    const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
    await applyTheme(out, THEME);
  } else console.warn("skill dir not given: theme colours not applied");
  fs.writeFileSync(path.join(HERE, "deck_layout.json"), JSON.stringify(LOG));
  console.log("wrote", out, `(${slideNo} slides)`);
}
build().catch((e) => { console.error(e); process.exit(1); });
