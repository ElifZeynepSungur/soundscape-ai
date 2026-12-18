"""Streamlit uygulamasının stil dosyası (CSS) (sorumlu: 3. kişi).

``ss-`` ile başlayan sınıflar ``soundscape.ui.components`` içindeki HTML
parçalarına aittir. Streamlit'in kendi öğelerini değiştiren birkaç kural,
sürümden sürüme değişmeyen ``data-testid`` özelliklerini ve ``key`` verilen
kapların ``st-key-...`` sınıfını kullanır; bunlardan biri değişirse yalnızca o
görsel dokunuş kaybolur, uygulama bozulmaz.

Hareketler (başlıktaki ses çubukları, kartların belirmesi, güven halkasının
dolması) işletim sisteminde "hareketi azalt" seçiliyse kapanır.
"""

CSS = """
:root {
  --ss-blue: #257de0; --ss-blue-dark: #1757ac; --ss-navy: #0e3d7e; --ss-night: #081a45; --ss-cyan: #5ec8f2;
  --ss-ink: #191919; --ss-ink-2: #5f6673; --ss-line: #e3e8ef; --ss-soft: #f3f6fa; --ss-bg: #f6f8fc;
  --ss-warn: #b25e00; --ss-warn-soft: #fff4e5; --ss-info: #1757ac; --ss-info-soft: #eef5fd;
  --ss-ok: #0a7a24; --ss-ok-soft: #e8f5ec;
  --ss-grad: linear-gradient(135deg, #1757ac 0%, #338ced 100%);
  --ss-shadow: 0 1px 2px rgba(16, 24, 40, .04), 0 8px 24px rgba(16, 24, 40, .06);
  --ss-shadow-lg: 0 18px 40px rgba(16, 24, 40, .12);
}

@keyframes ss-rise { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }
@keyframes ss-eq { from { transform: scaleY(.28); } to { transform: scaleY(1); } }
@keyframes ss-pulse { from { transform: scaleY(.55); } to { transform: scaleY(1); } }
@keyframes ss-ring { from { stroke-dasharray: 0 400; } }

/* --- Streamlit'in kendi çerçevesi ----------------------------------------------- */
[data-testid="stApp"] {
  background-image: radial-gradient(1100px 420px at 50% -160px, rgba(51, 140, 237, .16), transparent 70%);
  background-repeat: no-repeat;
}
[data-testid="stHeader"] { background: rgba(246, 248, 252, .78); backdrop-filter: blur(8px); }
[data-testid="stMainBlockContainer"] { padding-top: 2.6rem; max-width: 1180px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #e9f1fd 0%, #ffffff 55%); border-right: 1px solid var(--ss-line); }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size: 1rem; letter-spacing: .02em; }

/* Ses kaynağı seçimi: yuvarlak işaretler gizlenir, seçenekler büyük düğmelere dönüşür */
[data-testid="stRadioGroup"] > div { gap: 10px; flex-wrap: wrap; }
label[data-testid="stRadioOption"] {
  border: 1px solid var(--ss-line); border-radius: 14px; padding: 11px 20px; margin: 0; background: #fff;
  box-shadow: 0 1px 2px rgba(16, 24, 40, .05); transition: transform .15s, border-color .15s, box-shadow .15s, background .15s;
}
label[data-testid="stRadioOption"] > div > div:not([data-testid]) { display: none; }
label[data-testid="stRadioOption"] p { font-size: .98rem; font-weight: 600; color: var(--ss-ink); }
label[data-testid="stRadioOption"]:hover { transform: translateY(-1px); border-color: #9dc8f7; box-shadow: 0 6px 16px rgba(37, 125, 224, .14); }
label[data-testid="stRadioOption"]:has(input:checked) { background: var(--ss-grad); border-color: transparent; box-shadow: 0 8px 20px rgba(37, 125, 224, .32); }
label[data-testid="stRadioOption"]:has(input:checked) p { color: #fff; }
label[data-testid="stRadioOption"]:focus-visible { outline: 3px solid rgba(37, 125, 224, .45); outline-offset: 2px; }

/* Sekmeler: beyaz bir şerit içinde, seçili sekme mavi */
[data-testid="stTabs"] [role="tablist"] {
  gap: 4px; padding: 6px; margin: .4rem 0 .7rem; background: #fff; border: 1px solid var(--ss-line);
  border-radius: 16px; flex-wrap: wrap; box-shadow: var(--ss-shadow);
}
[data-testid="stTabs"] [role="tablist"]::before, [data-testid="stTabs"] [role="tablist"]::after { display: none; }
[data-testid="stTab"] { border-radius: 11px; padding: 9px 18px; height: auto; min-height: 0; transition: background .15s, box-shadow .15s; }
[data-testid="stTab"]:hover { background: var(--ss-soft); }
[data-testid="stTab"] p { font-size: .97rem; font-weight: 600; color: var(--ss-ink-2); }
[data-testid="stTab"][aria-selected="true"] { background: var(--ss-grad); box-shadow: 0 6px 16px rgba(37, 125, 224, .3); }
[data-testid="stTab"][aria-selected="true"] p { color: #fff; }
[data-testid="stTabs"] .react-aria-SelectionIndicator { display: none; }

[data-testid="stFileUploaderDropzoneInstructions"] span { display: block; white-space: normal; }
[data-testid="stFileUploaderDropzone"] {
  border-radius: 16px; border: 2px dashed #a9cdf6; padding: 1.4rem 1.3rem;
  background: linear-gradient(135deg, #f7fbff 0%, #edf4fe 100%); transition: border-color .15s, box-shadow .15s;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--ss-blue); box-shadow: 0 0 0 4px rgba(37, 125, 224, .1); }
[data-testid="stAudio"], [data-testid="stAudioInput"] { border-radius: 14px; }
[data-testid="stExpander"] details { border-radius: 14px; background: #fff; }

[data-testid="stBaseButton-primary"] {
  border-radius: 12px; font-weight: 600; border: none; background: var(--ss-grad);
  box-shadow: 0 6px 16px rgba(37, 125, 224, .3); transition: transform .15s, box-shadow .15s, filter .15s;
}
[data-testid="stBaseButton-primary"]:hover { transform: translateY(-1px); filter: brightness(1.07); box-shadow: 0 10px 22px rgba(37, 125, 224, .38); }
[data-testid="stDownloadButton"] button { border-radius: 12px; padding: .6rem 1.1rem; font-weight: 600; }

/* key="ss-card-..." verilen kenarlıklı kaplar: grafiklerin ve giriş alanının beyaz kartı */
[class*="st-key-ss-card"] {
  background: #fff; border: 1px solid var(--ss-line) !important; border-radius: 18px !important;
  box-shadow: var(--ss-shadow); padding: 1.1rem 1.25rem .9rem !important;
}

/* --- Başlık bandı -------------------------------------------------------------- */
.ss-header {
  position: relative; overflow: hidden; isolation: isolate; display: flex; align-items: center; gap: 24px;
  min-height: 172px; padding: 34px 38px; border-radius: 24px; margin-bottom: 1rem; color: #fff;
  background:
    radial-gradient(520px 260px at 92% 118%, rgba(94, 200, 242, .55), transparent 62%),
    radial-gradient(460px 240px at 6% -28%, rgba(132, 94, 247, .5), transparent 60%),
    linear-gradient(125deg, #081a45 0%, #0f3a8a 52%, #1f6fe0 100%);
  box-shadow: 0 22px 48px rgba(14, 42, 102, .3);
  animation: ss-rise .6s ease-out both;
}
.ss-header::before, .ss-hero::before, .ss-hash::before {
  content: ""; position: absolute; inset: 0; z-index: -1; pointer-events: none;
  background-image: radial-gradient(rgba(255, 255, 255, .16) 1px, transparent 1.3px); background-size: 18px 18px;
  -webkit-mask-image: linear-gradient(100deg, transparent 20%, #000 80%); mask-image: linear-gradient(100deg, transparent 20%, #000 80%);
}
.ss-header .ss-logo { width: 78px; height: 78px; flex: none; filter: drop-shadow(0 10px 22px rgba(0, 0, 0, .32)); }
.ss-header .ss-logo g rect { transform-box: fill-box; transform-origin: center; animation: ss-pulse 1.2s ease-in-out infinite alternate; }
.ss-header .ss-logo g rect:nth-child(2) { animation-delay: -.45s; }
.ss-header .ss-logo g rect:nth-child(3) { animation-delay: -.9s; }
.ss-header .ss-logo g rect:nth-child(4) { animation-delay: -.25s; }
.ss-header .ss-logo g rect:nth-child(5) { animation-delay: -.7s; }
.ss-header .ss-title { font-size: 2.75rem; font-weight: 800; line-height: 1.05; letter-spacing: -.02em; }
.ss-header .ss-title span {
  background: linear-gradient(90deg, #7fd6ff, #c9b8ff); -webkit-background-clip: text; background-clip: text; color: transparent;
}
.ss-header .ss-tagline { margin-top: .45rem; font-size: 1.1rem; color: rgba(255, 255, 255, .86); }
.ss-header .ss-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 1rem; }
.ss-pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 13px; border-radius: 999px; font-size: .82rem; font-weight: 600;
  color: #fff; background: rgba(255, 255, 255, .12); border: 1px solid rgba(255, 255, 255, .24); backdrop-filter: blur(6px);
}
.ss-eq {
  position: absolute; right: 36px; top: 24px; bottom: 24px; z-index: -1; display: flex; align-items: center; gap: 5px;
  opacity: .55; pointer-events: none;
}
.ss-eq i {
  display: block; width: 5px; height: var(--h); border-radius: 3px;
  background: linear-gradient(180deg, rgba(94, 200, 242, .45), #ffffff 50%, rgba(94, 200, 242, .45));
  animation: ss-eq 1.5s ease-in-out var(--d) infinite alternate;
}
.ss-disclaimer {
  display: inline-block; font-size: .84rem; color: var(--ss-ink-2); margin: 0 0 1.1rem 2px; padding: 5px 13px;
  border-radius: 999px; background: #fff; border: 1px solid var(--ss-line);
}

/* --- Bölüm başlıkları ve karşılama ekranı ---------------------------------------- */
.ss-section { display: flex; gap: 12px; align-items: center; margin: 1.3rem 0 .6rem; }
.ss-section .ss-section-icon {
  width: 42px; height: 42px; border-radius: 13px; display: grid; place-items: center; font-size: 20px; flex: none;
  background: linear-gradient(135deg, #ffffff, #e2eeff); border: 1px solid #d3e4fb; box-shadow: 0 4px 12px rgba(37, 125, 224, .12);
}
.ss-section .ss-section-title { font-size: 1.14rem; font-weight: 700; color: var(--ss-ink); }
.ss-section .ss-section-sub { font-size: .85rem; color: var(--ss-ink-2); }

.ss-card { background: #fff; border: 1px solid var(--ss-line); border-radius: 18px; padding: 18px 20px; box-shadow: var(--ss-shadow); }
.ss-grid { display: grid; gap: 14px; grid-template-columns: repeat(5, 1fr); margin: .2rem 0 1.2rem; }
.ss-scene {
  position: relative; overflow: hidden; display: flex; flex-direction: column; gap: 12px; padding: 20px 16px 18px;
  background: linear-gradient(180deg, var(--soft) 0%, #ffffff 62%);
  transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease; animation: ss-rise .5s ease-out both;
}
.ss-scene::before {
  content: ""; position: absolute; left: 0; right: 0; top: 0; height: 4px;
  background: linear-gradient(90deg, var(--accent), color-mix(in srgb, var(--accent) 35%, #ffffff));
}
.ss-scene:hover {
  transform: translateY(-5px); border-color: color-mix(in srgb, var(--accent) 35%, #ffffff);
  box-shadow: 0 16px 32px color-mix(in srgb, var(--accent) 22%, transparent);
}
.ss-grid .ss-scene:nth-child(2) { animation-delay: .06s; }
.ss-grid .ss-scene:nth-child(3) { animation-delay: .12s; }
.ss-grid .ss-scene:nth-child(4) { animation-delay: .18s; }
.ss-grid .ss-scene:nth-child(5) { animation-delay: .24s; }
.ss-scene .ss-emoji {
  flex: none; width: 56px; height: 56px; border-radius: 16px; display: grid; place-items: center; font-size: 30px; background: #fff;
  box-shadow: 0 8px 18px color-mix(in srgb, var(--accent) 24%, transparent), inset 0 0 0 1px color-mix(in srgb, var(--accent) 22%, #ffffff);
}
.ss-scene b { display: block; font-size: 1rem; line-height: 1.3; margin-bottom: 4px; }
.ss-scene span { display: block; font-size: .83rem; color: var(--ss-ink-2); line-height: 1.45; }
.ss-h { font-size: 1.15rem; font-weight: 700; margin: 1.2rem 0 .2rem; }
.ss-sub { font-size: .9rem; color: var(--ss-ink-2); margin-bottom: .4rem; }

/* Analiz adımları: çizgiyle bağlı numaralı adımlar */
.ss-flow { position: relative; display: grid; grid-template-columns: repeat(6, 1fr); gap: 14px; margin: .3rem 0 1.4rem; }
.ss-flow::before {
  content: ""; position: absolute; top: 19px; left: 8.33%; right: 8.33%; height: 3px; border-radius: 3px;
  background: linear-gradient(90deg, #9dc8f7, #338ced 50%, #6a4ce2);
}
.ss-step { position: relative; display: flex; flex-direction: column; align-items: center; text-align: center; animation: ss-rise .5s ease-out both; }
.ss-flow .ss-step:nth-child(2) { animation-delay: .06s; }
.ss-flow .ss-step:nth-child(3) { animation-delay: .12s; }
.ss-flow .ss-step:nth-child(4) { animation-delay: .18s; }
.ss-flow .ss-step:nth-child(5) { animation-delay: .24s; }
.ss-flow .ss-step:nth-child(6) { animation-delay: .3s; }
.ss-step .ss-n {
  width: 40px; height: 40px; border-radius: 50%; display: grid; place-items: center; font-size: .95rem; font-weight: 800;
  color: #fff; background: var(--ss-grad); margin-bottom: 12px;
  box-shadow: 0 0 0 5px var(--ss-bg), 0 8px 18px rgba(37, 125, 224, .35);
}
.ss-step .ss-step-card {
  width: 100%; flex: 1; background: #fff; border: 1px solid var(--ss-line); border-radius: 16px; padding: 14px 12px;
  box-shadow: var(--ss-shadow); transition: transform .2s ease, box-shadow .2s ease;
}
.ss-step .ss-step-card:hover { transform: translateY(-3px); box-shadow: var(--ss-shadow-lg); }
.ss-step .ss-step-icon { font-size: 1.65rem; line-height: 1; }
.ss-step b { display: block; font-size: .95rem; margin: 8px 0 3px; }
.ss-step span { display: block; font-size: .8rem; color: var(--ss-ink-2); line-height: 1.4; }

/* --- Sonuç kartı ---------------------------------------------------------------- */
.ss-hero {
  position: relative; overflow: hidden; isolation: isolate;
  display: grid; grid-template-columns: auto 1fr auto; gap: 24px; align-items: center;
  padding: 28px 30px; border-radius: 24px; margin: .8rem 0 1rem; color: #fff;
  background:
    radial-gradient(420px 220px at 88% -10%, rgba(255, 255, 255, .24), transparent 65%),
    linear-gradient(120deg, color-mix(in srgb, var(--accent) 46%, #0a1430) 0%, color-mix(in srgb, var(--accent) 88%, #0a1430) 100%);
  box-shadow: 0 20px 44px color-mix(in srgb, var(--accent) 32%, transparent);
  animation: ss-rise .55s ease-out both;
}
.ss-hero .ss-mark {
  position: absolute; right: 160px; bottom: -46px; z-index: -1; font-size: 180px; line-height: 1; opacity: .1;
  transform: rotate(-12deg); filter: grayscale(1) brightness(3); pointer-events: none;
}
.ss-hero .ss-icon {
  width: 92px; height: 92px; border-radius: 26px; display: grid; place-items: center; font-size: 48px;
  background: rgba(255, 255, 255, .16); border: 1px solid rgba(255, 255, 255, .32);
  box-shadow: 0 12px 28px rgba(0, 0, 0, .2); backdrop-filter: blur(8px);
}
.ss-eyebrow { font-size: .74rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; color: var(--ss-ink-2); }
.ss-hero .ss-eyebrow { color: rgba(255, 255, 255, .78); }
.ss-hero .ss-scene-name { font-size: 2.6rem; font-weight: 800; line-height: 1.05; margin: .25rem 0 .35rem; color: #fff; letter-spacing: -.01em; }
.ss-runner { font-size: .93rem; color: rgba(255, 255, 255, .88); margin-bottom: .75rem; }
.ss-runner b { color: #fff; }
.ss-badges { display: flex; flex-wrap: wrap; gap: 6px; }
.ss-badge {
  display: inline-flex; align-items: center; gap: 5px; padding: 4px 11px; border-radius: 999px; font-size: .78rem; font-weight: 700;
  color: #fff; background: rgba(255, 255, 255, .14); border: 1px solid rgba(255, 255, 255, .28);
}
.ss-badge.warn { background: #fff3e0; color: #8a4500; border-color: #ffd8a8; }
.ss-ring { position: relative; width: 128px; height: 128px; }
.ss-ring svg { width: 128px; height: 128px; transform: rotate(-90deg); overflow: visible; }
.ss-ring .ss-ring-track { stroke: rgba(255, 255, 255, .2); }
.ss-ring .ss-ring-bar { stroke: #fff; filter: drop-shadow(0 0 6px rgba(255, 255, 255, .55)); animation: ss-ring 1.3s cubic-bezier(.2, .8, .2, 1) .15s both; }
.ss-ring .ss-ring-text { position: absolute; inset: 0; display: grid; place-content: center; text-align: center; }
.ss-ring .ss-ring-value { font-size: 1.85rem; font-weight: 800; line-height: 1; color: #fff; }
.ss-ring .ss-ring-label { font-size: .74rem; color: rgba(255, 255, 255, .82); font-weight: 600; margin-top: 4px; }

.ss-kpis-wrap { container-type: inline-size; }
.ss-kpis { display: grid; gap: 12px; grid-template-columns: repeat(6, 1fr); margin-bottom: 1rem; }
@container (max-width: 900px) { .ss-kpis { grid-template-columns: repeat(3, 1fr); } }
@container (max-width: 480px) { .ss-kpis { grid-template-columns: repeat(2, 1fr); } }
/* Etiket üstte bütün genişlikte, simge ve değer altta yan yana */
.ss-kpi {
  display: grid; grid-template-columns: auto 1fr; grid-template-areas: "label label" "icon value";
  column-gap: 9px; row-gap: 7px; align-items: center; background: #fff; border: 1px solid var(--ss-line); border-radius: 16px;
  padding: 12px 14px; box-shadow: var(--ss-shadow); animation: ss-rise .5s ease-out .1s both;
}
.ss-kpi:not(:has(.ss-kpi-icon)) { grid-template-columns: 0 1fr; column-gap: 0; }
.ss-kpi .ss-kpi-icon {
  grid-area: icon; width: 32px; height: 32px; border-radius: 10px; display: grid; place-items: center; font-size: 17px;
  background: var(--ss-info-soft);
}
.ss-kpi .ss-kpi-label { grid-area: label; font-size: .76rem; color: var(--ss-ink-2); font-weight: 600; }
.ss-kpi .ss-kpi-value {
  grid-area: value; font-size: 1.2rem; font-weight: 800; font-variant-numeric: tabular-nums; color: var(--ss-ink);
  white-space: nowrap; min-width: 0; overflow: hidden; text-overflow: ellipsis;  /* "10.0 sn" iki satıra bölünmesin */
}
.ss-kpi .ss-kpi-unit { font-size: .72em; font-weight: 700; color: var(--ss-ink-2); }

/* --- Sekme içerikleri ----------------------------------------------------------- */
.ss-finding {
  display: flex; gap: 12px; align-items: flex-start; padding: 13px 16px; border-radius: 14px; margin-bottom: 8px;
  border: 1px solid var(--ss-line); background: #fff; box-shadow: var(--ss-shadow);
}
.ss-finding.warn { border-left: 5px solid #f59f00; background: #fffaf2; }
.ss-finding.info { border-left: 5px solid var(--ss-blue); background: #f7fbff; }
.ss-finding.ok { border-left: 5px solid #0aac23; background: #f5fbf6; }
.ss-finding .ss-finding-icon { font-size: 1.15rem; line-height: 1.4; }
.ss-finding .ss-finding-text { font-size: .93rem; line-height: 1.45; }

.ss-hash {
  position: relative; overflow: hidden; isolation: isolate; border-radius: 18px; padding: 18px 20px; color: #fff; margin-bottom: .6rem;
  background: radial-gradient(400px 160px at 100% 0%, rgba(94, 200, 242, .35), transparent 60%), linear-gradient(125deg, #081a45, #0f3a8a 60%, #1757ac);
  box-shadow: 0 14px 32px rgba(14, 42, 102, .26);
}
.ss-hash .ss-eyebrow { color: rgba(255, 255, 255, .75); }
.ss-hash code {
  display: block; margin-top: 8px; font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: 1.05rem;
  letter-spacing: .05em; word-spacing: .4em; color: #e8f4ff; background: transparent; padding: 0; white-space: normal; word-break: break-all;
}

.ss-model { display: flex; gap: 10px; align-items: center; padding: 10px 12px; border-radius: 12px; border: 1px solid var(--ss-line); background: #fff; box-shadow: var(--ss-shadow); }
.ss-model .ss-dot { width: 10px; height: 10px; border-radius: 50%; flex: none; box-shadow: 0 0 0 4px rgba(16, 24, 40, .06); }
.ss-model b { display: block; font-size: .9rem; }
.ss-model span { display: block; font-size: .78rem; color: var(--ss-ink-2); line-height: 1.35; }
.ss-scores { display: grid; gap: 8px; }
.ss-scores-head { font-size: .78rem; color: var(--ss-ink-2); line-height: 1.4; margin-bottom: 2px; }
.ss-score { display: grid; grid-template-columns: minmax(0, 1fr) 58px 36px; gap: 8px; align-items: center; font-size: .8rem; }
.ss-score span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ss-score-bar { height: 8px; border-radius: 4px; background: var(--ss-line); overflow: hidden; }
.ss-score-bar i { display: block; height: 100%; border-radius: 4px; background: var(--ss-grad); }
.ss-score b { text-align: right; font-variant-numeric: tabular-nums; }

.ss-report { padding: 4px 2px 10px; }
.ss-report-icon {
  width: 54px; height: 54px; border-radius: 16px; display: grid; place-items: center; font-size: 27px; margin-bottom: 10px;
  background: linear-gradient(135deg, #ffffff, #e2eeff); border: 1px solid #d3e4fb; box-shadow: 0 6px 16px rgba(37, 125, 224, .14);
}
.ss-report-title { font-size: 1.12rem; font-weight: 700; }
.ss-report-text { font-size: .9rem; color: var(--ss-ink-2); margin: 2px 0 10px; line-height: 1.45; }
.ss-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.ss-chip { font-size: .78rem; font-weight: 600; padding: 3px 10px; border-radius: 999px; background: var(--ss-soft); border: 1px solid var(--ss-line); color: var(--ss-ink); }

.ss-footer {
  display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: 8px; text-align: center;
  font-size: .82rem; color: var(--ss-ink-2); margin: 2.6rem 0 .6rem; padding-top: 1.1rem; border-top: 1px solid var(--ss-line);
}
.ss-footer .ss-mini-logo { width: 22px; height: 22px; flex: none; }
.ss-footer b { color: var(--ss-ink); }

/* --- Hareket istemeyenler ve dar ekranlar ---------------------------------------- */
@media (prefers-reduced-motion: reduce) {
  [class*="ss-"], [class*="ss-"] *, [class*="ss-"]::before { animation: none !important; transition: none !important; }
}
@media (max-width: 1000px) {
  .ss-grid { grid-template-columns: repeat(3, 1fr); }
  .ss-flow { grid-template-columns: repeat(3, 1fr); row-gap: 18px; }
  .ss-flow::before { display: none; }
  .ss-eq { opacity: .3; }
}
@media (max-width: 760px) {
  .ss-grid { grid-template-columns: 1fr; }
  .ss-scene { flex-direction: row; align-items: center; }
  .ss-flow { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 720px) {
  .ss-header { padding: 22px; gap: 12px; flex-direction: column; align-items: flex-start; min-height: 0; }
  .ss-header .ss-title { font-size: 1.9rem; }
  .ss-header .ss-tagline { font-size: .95rem; }
  .ss-header .ss-logo { width: 54px; height: 54px; }
  .ss-eq { display: none; }
  .ss-pill { font-size: .74rem; padding: 3px 10px; }
  .ss-hero { grid-template-columns: 1fr auto; grid-template-areas: "icon ring" "text text"; padding: 20px; gap: 14px; }
  .ss-hero .ss-icon { grid-area: icon; width: 66px; height: 66px; font-size: 34px; border-radius: 18px; }
  .ss-hero .ss-hero-text { grid-area: text; }
  .ss-hero .ss-ring { grid-area: ring; width: 104px; height: 104px; }
  .ss-hero .ss-ring svg { width: 104px; height: 104px; }
  .ss-hero .ss-scene-name { font-size: 1.9rem; }
  .ss-hero .ss-mark { right: -20px; font-size: 130px; }
}
"""


def uploader_css(extensions: list[str] | tuple[str, ...], max_mb: int) -> str:
    """Dosya yükleme alanının Türkçe yazıları; Streamlit'in kendi yazıları İngilizce.

    Özgün yazı sıfır boyuta küçültülür ve Türkçesi onun arkasına yazılır;
    böylece ekran okuyucular Streamlit'in etiketini yine okuyabilir.
    """
    formats = ", ".join(e.upper() for e in extensions)
    return f"""
[data-testid="stFileUploaderDropzone"] button p {{ font-size: 0; }}
[data-testid="stFileUploaderDropzone"] button p::after {{ content: "Dosya seç"; font-size: .9rem; font-weight: 600; }}
[data-testid="stFileUploaderDropzoneInstructions"] span {{ font-size: 0; }}
[data-testid="stFileUploaderDropzoneInstructions"] span::after {{
  content: "Sürükleyip bırakın ya da seçin · {formats} · en fazla {max_mb} MB"; font-size: .88rem;
}}
"""
