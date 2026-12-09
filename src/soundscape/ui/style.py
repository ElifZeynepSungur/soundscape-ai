"""Streamlit uygulamasının stil dosyası (CSS) (sorumlu: 3. kişi).

``ss-`` ile başlayan sınıflar ``soundscape.ui.components`` içindeki HTML
parçalarına aittir. Streamlit'in kendi öğelerini değiştiren birkaç kural,
sürümden sürüme değişmeyen ``data-testid`` özelliklerini kullanır; bunlardan
biri değişirse yalnızca o görsel dokunuş kaybolur, uygulama bozulmaz.
"""

CSS = """
:root {
  --ss-blue: #257de0; --ss-blue-dark: #1757ac; --ss-navy: #0e3d7e;
  --ss-ink: #191919; --ss-ink-2: #5f6673; --ss-line: #e3e8ef; --ss-soft: #f3f6fa;
  --ss-warn: #b25e00; --ss-warn-soft: #fff4e5; --ss-info: #1757ac; --ss-info-soft: #eef5fd;
  --ss-ok: #0a7a24; --ss-ok-soft: #e8f5ec;
  --ss-shadow: 0 6px 24px rgba(16, 24, 40, .06);
}

/* --- Streamlit'in kendi çerçevesi ----------------------------------------------- */
[data-testid="stMainBlockContainer"] { padding-top: 3rem; max-width: 1180px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #f3f6fa 0%, #ffffff 60%); border-right: 1px solid var(--ss-line); }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size: 1rem; letter-spacing: .02em; }

[data-testid="stRadioGroup"] > div { gap: 10px; flex-wrap: wrap; }
label[data-testid="stRadioOption"] {
  border: 1px solid var(--ss-line); border-radius: 12px; padding: 10px 18px 10px 12px;
  background: #fff; margin: 0; transition: border-color .15s, box-shadow .15s, background .15s;
}
label[data-testid="stRadioOption"]:hover { border-color: #9dc8f7; }
label[data-testid="stRadioOption"]:has(input:checked) {
  border-color: var(--ss-blue); background: var(--ss-info-soft); box-shadow: 0 0 0 3px rgba(37, 125, 224, .12);
}

[data-testid="stTabs"] [role="tablist"] {
  gap: 4px; padding: 5px; margin-bottom: .4rem; background: var(--ss-soft);
  border: 1px solid var(--ss-line); border-radius: 14px; flex-wrap: wrap;
}
[data-testid="stTabs"] [role="tablist"]::before, [data-testid="stTabs"] [role="tablist"]::after { display: none; }
[data-testid="stTab"] { border-radius: 10px; padding: 8px 16px; height: auto; min-height: 0; transition: background .15s; }
[data-testid="stTab"]:hover { background: rgba(255, 255, 255, .7); }
[data-testid="stTab"] p { font-size: .97rem; font-weight: 600; color: var(--ss-ink-2); }
[data-testid="stTab"][aria-selected="true"] { background: #fff; box-shadow: 0 1px 4px rgba(16, 24, 40, .14); }
[data-testid="stTab"][aria-selected="true"] p { color: var(--ss-blue-dark); }
[data-testid="stTabs"] .react-aria-SelectionIndicator { display: none; }

[data-testid="stFileUploaderDropzoneInstructions"] span { display: block; white-space: normal; }
[data-testid="stFileUploaderDropzone"] { border-radius: 14px; border: 1.5px dashed #9dc8f7; background: #f8fbff; padding: 1.1rem 1.2rem; }
[data-testid="stAudio"], [data-testid="stAudioInput"] { border-radius: 14px; }
[data-testid="stDownloadButton"] button { border-radius: 10px; padding: .55rem 1.1rem; font-weight: 600; }
[data-testid="stBaseButton-primary"] { border-radius: 10px; font-weight: 600; }

/* --- Başlık bandı -------------------------------------------------------------- */
.ss-header {
  position: relative; overflow: hidden; display: flex; align-items: center; gap: 20px;
  padding: 26px 30px; border-radius: 20px; margin-bottom: 1.3rem; color: #fff;
  background: linear-gradient(120deg, #0e3d7e 0%, #1757ac 45%, #338ced 100%);
  box-shadow: 0 12px 32px rgba(23, 87, 172, .28);
}
.ss-header .ss-logo { width: 64px; height: 64px; flex: none; filter: drop-shadow(0 6px 14px rgba(0,0,0,.25)); }
.ss-header .ss-title { font-size: 2.15rem; font-weight: 800; line-height: 1.1; letter-spacing: -.01em; }
.ss-header .ss-tagline { margin-top: .3rem; font-size: 1.05rem; color: rgba(255,255,255,.88); }
.ss-header .ss-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: .85rem; }
.ss-pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 999px;
  font-size: .82rem; font-weight: 600; background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.28);
}
.ss-header .ss-wave { position: absolute; right: -20px; bottom: -28px; width: 360px; opacity: .16; pointer-events: none; }
.ss-disclaimer { font-size: .85rem; color: var(--ss-ink-2); margin: -.4rem 0 1.1rem 4px; }

/* --- Kartlar ------------------------------------------------------------------- */
.ss-card { background: #fff; border: 1px solid var(--ss-line); border-radius: 16px; padding: 18px 20px; box-shadow: var(--ss-shadow); }
.ss-grid { display: grid; gap: 12px; grid-template-columns: repeat(5, 1fr); margin: .4rem 0 1.2rem; }
.ss-scene { display: flex; flex-direction: column; gap: 10px; padding: 16px; border-top: 4px solid var(--accent); }
.ss-scene .ss-emoji { flex: none; width: 48px; height: 48px; border-radius: 14px; display: grid; place-items: center; font-size: 26px; }
.ss-scene b { display: block; font-size: .98rem; line-height: 1.3; margin-bottom: 4px; }
.ss-scene span { display: block; font-size: .82rem; color: var(--ss-ink-2); line-height: 1.4; }
.ss-h { font-size: 1.15rem; font-weight: 700; margin: 1.2rem 0 .2rem; }
.ss-sub { font-size: .9rem; color: var(--ss-ink-2); margin-bottom: .4rem; }

.ss-flow { display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin: .4rem 0 1.2rem; }
.ss-step { flex: 1 1 130px; background: #fff; border: 1px solid var(--ss-line); border-radius: 14px; padding: 12px 14px; box-shadow: var(--ss-shadow); }
.ss-step .ss-n { font-size: .72rem; font-weight: 700; color: var(--ss-blue); letter-spacing: .06em; }
.ss-step b { display: block; font-size: .95rem; margin: 2px 0; }
.ss-step span { display: block; font-size: .8rem; color: var(--ss-ink-2); line-height: 1.4; }
.ss-arrow { align-self: center; color: #9dc8f7; font-size: 1.3rem; font-weight: 700; }

/* --- Sonuç kartı ve sekme içerikleri ------------------------------------------- */
.ss-hero {
  display: grid; grid-template-columns: auto 1fr auto; gap: 22px; align-items: center;
  padding: 24px 26px; border-radius: 20px; border: 1px solid var(--ss-line); margin: .6rem 0 .9rem;
  background: linear-gradient(120deg, var(--soft) 0%, #ffffff 75%); box-shadow: var(--ss-shadow);
}
.ss-hero .ss-icon {
  width: 84px; height: 84px; border-radius: 24px; display: grid; place-items: center; font-size: 44px;
  background: var(--accent); box-shadow: 0 10px 24px rgba(16, 24, 40, .18);
}
.ss-eyebrow { font-size: .74rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; color: var(--ss-ink-2); }
.ss-hero .ss-scene-name { font-size: 2.1rem; font-weight: 800; line-height: 1.1; margin: .2rem 0 .55rem; color: var(--ss-ink); }
.ss-badges { display: flex; flex-wrap: wrap; gap: 6px; }
.ss-badge { display: inline-flex; align-items: center; gap: 5px; padding: 3px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700; border: 1px solid transparent; }
.ss-badge.warn { background: var(--ss-warn-soft); color: var(--ss-warn); border-color: #ffd8a8; }
.ss-badge.info { background: var(--ss-info-soft); color: var(--ss-info); border-color: #cce3fd; }
.ss-badge.ok { background: var(--ss-ok-soft); color: var(--ss-ok); border-color: #bfe3c9; }
.ss-ring { position: relative; width: 112px; height: 112px; }
.ss-ring svg { width: 112px; height: 112px; transform: rotate(-90deg); }
.ss-ring .ss-ring-text { position: absolute; inset: 0; display: grid; place-content: center; text-align: center; }
.ss-ring .ss-ring-value { font-size: 1.6rem; font-weight: 800; line-height: 1; color: var(--ss-ink); }
.ss-ring .ss-ring-label { font-size: .72rem; color: var(--ss-ink-2); font-weight: 600; margin-top: 3px; }

.ss-kpis { display: grid; gap: 10px; grid-template-columns: repeat(6, 1fr); margin-bottom: .9rem; }
.ss-kpi { background: #fff; border: 1px solid var(--ss-line); border-radius: 14px; padding: 10px 14px; }
.ss-kpi .ss-kpi-label { font-size: .75rem; color: var(--ss-ink-2); font-weight: 600; }
.ss-kpi .ss-kpi-value { font-size: 1.12rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }

.ss-section { display: flex; gap: 12px; align-items: center; margin: 1.1rem 0 .5rem; }
.ss-section .ss-section-icon { width: 38px; height: 38px; border-radius: 12px; display: grid; place-items: center; font-size: 19px; background: var(--ss-info-soft); flex: none; }
.ss-section .ss-section-title { font-size: 1.08rem; font-weight: 700; }
.ss-section .ss-section-sub { font-size: .84rem; color: var(--ss-ink-2); }

.ss-finding { display: flex; gap: 12px; align-items: flex-start; padding: 12px 16px; border-radius: 14px; margin-bottom: 8px; border: 1px solid var(--ss-line); background: #fff; }
.ss-finding.warn { border-left: 5px solid #f59f00; background: #fffaf2; }
.ss-finding.info { border-left: 5px solid var(--ss-blue); background: #f7fbff; }
.ss-finding.ok { border-left: 5px solid #0aac23; background: #f5fbf6; }
.ss-finding .ss-finding-icon { font-size: 1.15rem; line-height: 1.4; }
.ss-finding .ss-finding-text { font-size: .93rem; line-height: 1.45; }

.ss-hash { border-radius: 16px; padding: 16px 18px; background: linear-gradient(120deg, #0e3d7e, #1757ac); color: #fff; margin-bottom: .6rem; box-shadow: var(--ss-shadow); }
.ss-hash .ss-eyebrow { color: rgba(255,255,255,.75); }
.ss-hash code { display: block; margin-top: 6px; font-size: 1.02rem; letter-spacing: .04em; word-spacing: .35em; color: #fff; background: transparent; padding: 0; white-space: normal; word-break: break-all; }

.ss-model { display: flex; gap: 10px; align-items: center; padding: 10px 12px; border-radius: 12px; border: 1px solid var(--ss-line); background: #fff; }
.ss-model .ss-dot { width: 10px; height: 10px; border-radius: 50%; flex: none; }
.ss-model b { display: block; font-size: .9rem; }
.ss-model span { display: block; font-size: .78rem; color: var(--ss-ink-2); line-height: 1.35; }

.ss-report { padding: 4px 2px 10px; }
.ss-report-icon { width: 52px; height: 52px; border-radius: 16px; display: grid; place-items: center; font-size: 26px; background: var(--ss-info-soft); margin-bottom: 10px; }
.ss-report-title { font-size: 1.12rem; font-weight: 700; }
.ss-report-text { font-size: .9rem; color: var(--ss-ink-2); margin: 2px 0 10px; line-height: 1.45; }
.ss-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.ss-chip { font-size: .78rem; font-weight: 600; padding: 3px 10px; border-radius: 999px; background: var(--ss-soft); border: 1px solid var(--ss-line); color: var(--ss-ink); }

.ss-footer { text-align: center; font-size: .8rem; color: var(--ss-ink-2); margin: 2.4rem 0 .6rem; padding-top: 1rem; border-top: 1px solid var(--ss-line); }

@media (max-width: 1200px) {
  .ss-kpis { grid-template-columns: repeat(3, 1fr); }
}
@media (max-width: 760px) {
  .ss-grid { grid-template-columns: 1fr; }
  .ss-scene { flex-direction: row; align-items: center; border-top: 1px solid var(--ss-line); border-left: 4px solid var(--accent); }
  .ss-kpis { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 720px) {
  .ss-header { padding: 20px; gap: 12px; flex-direction: column; align-items: flex-start; }
  .ss-header .ss-title { font-size: 1.6rem; }
  .ss-header .ss-tagline { font-size: .95rem; }
  .ss-header .ss-logo { width: 48px; height: 48px; }
  .ss-pill { font-size: .74rem; padding: 3px 10px; }
  .ss-hero { grid-template-columns: 1fr auto; grid-template-areas: "icon ring" "text text"; padding: 18px; gap: 14px; }
  .ss-hero .ss-icon { grid-area: icon; width: 64px; height: 64px; font-size: 34px; border-radius: 18px; }
  .ss-hero .ss-hero-text { grid-area: text; }
  .ss-hero .ss-ring { grid-area: ring; }
  .ss-hero .ss-scene-name { font-size: 1.7rem; }
  .ss-arrow { display: none; }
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
