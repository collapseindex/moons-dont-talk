"""Offline workspace styling and browser-local appearance controls."""

APP_CSS = r"""
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font:14px/1.6 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif;
       display:flex; min-height:100vh; }
aside { width:248px; flex:none; background:var(--sky); border-right:1px solid var(--rule);
        padding:28px 16px; position:sticky; top:0; height:100vh; overflow-y:auto; display:flex; flex-direction:column; }
aside .brand { display:flex; align-items:center; gap:10px; margin:0 0 38px;
               position:relative; z-index:1; }
aside .brand b { font-size:16px; font-weight:600; letter-spacing:-0.03em; }
aside .brand em { display:block; font-style:normal; font-size:11px; color:var(--ink3); }
.step { display:flex; gap:11px; align-items:flex-start; padding:13px 12px; border-radius:10px;
        text-decoration:none; color:var(--ink2); position:relative; z-index:1; margin-bottom:2px; }
.step:hover { background:var(--accent-soft); }
.step.active { background:var(--panel); color:var(--ink); box-shadow:0 1px 3px #0000000f; }
.step .num, .step .tick { flex:none; width:22px; height:22px; border-radius:50%;
  display:grid; place-items:center; font-size:11px; font-weight:600;
  background:var(--rule); color:var(--ink2); margin-top:1px; }
.step.done .tick { background:var(--pass); color:var(--bg); }
/* An empty mark is a category with nothing in it yet, not a locked one. */
.step .num { background:transparent; border:1px dashed var(--rule); }
.step.active .num { border-color:transparent; }
.step.active .num { background:var(--accent); color:var(--bg); }
.step .lbl b { font-size:14px; font-weight:600; display:block; }
.step .lbl em { font-style:normal; font-size:12px; color:var(--ink3); line-height:1.35;
                display:block; margin-top:1px; }
.sep { height:1px; background:var(--rule); margin:12px 10px; position:relative; z-index:1; }
.step.side .num { background:transparent; color:var(--ink3); font-size:9px; }
.step.side.active .num { color:var(--accent); }
aside .foot { position:relative; margin: auto 12px 0; padding-top:36px; font-size:11px;
              color:var(--ink3); z-index:1; }
main { width:100%; padding:40px clamp(22px,4vw,64px) 80px; max-width:1260px; margin:0 auto; min-width:0; }
h1 { font-family:Fredoka,ui-rounded,ui-sans-serif,sans-serif; font-size:clamp(28px,3vw,40px); font-weight:600; margin:0 0 10px; line-height:1.2; letter-spacing:-0.035em; }
h2 { font-size:13px; text-transform:uppercase; letter-spacing:.08em; color:var(--ink2);
     margin:30px 0 8px; font-weight:600; }
.lede { color:var(--ink2); margin:0 0 30px; max-width:72ch; font-size:15px; line-height:1.7; }
.panel { background:var(--panel); border:1px solid var(--rule); border-radius:12px;
         padding:24px; margin-bottom:20px; overflow-x:auto; }
label { display:block; font-size:11px; font-weight:600; color:var(--ink2); margin:0 0 8px;
        text-transform:uppercase; letter-spacing:.05em; }
input, select { font:inherit; font-size:14px; padding:11px 13px; border:1px solid var(--rule);
  border-radius:6px; background:var(--bg); color:var(--ink); width:100%; }
input:focus, select:focus { outline:2px solid var(--accent); outline-offset:1px; }
.row { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:18px;
       margin-bottom:18px; }
button { font:inherit; font-weight:600; font-size:14px; padding:12px 20px; border:0;
  border-radius:6px; background:var(--accent); color:var(--bg); cursor:pointer; }
button:hover { filter:brightness(1.08); }
button[disabled] { opacity:.45; cursor:default; filter:none; }
button.ghost { background:transparent; color:var(--accent); border:1px solid var(--accent); }
table { width:100%; border-collapse:collapse; font-size:13px; }
th, td { text-align:left; padding:11px 12px; border-bottom:1px solid var(--rule);
         vertical-align:top; max-width:340px; overflow:hidden; text-overflow:ellipsis;
         white-space:nowrap; }
th { font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--ink3); }
td.mono, .mono { font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; }
.st { font-weight:600; font-size:11px; letter-spacing:.05em; white-space:nowrap; width:96px; }
.PASS { color:var(--pass); } .WARN { color:var(--warn); }
.FAIL { color:var(--fail); } .UNAVAILABLE, .NA { color:var(--na); }
.dot { display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:6px;
       background:currentColor; vertical-align:middle; }
.note { font-size:12.5px; color:var(--ink3); }
.err { color:var(--fail); border-left:3px solid var(--fail); padding:8px 12px;
       background:var(--panel); border-radius:0 6px 6px 0; }
.big { font-size:36px; font-weight:600; letter-spacing:-0.01em; font-variant-numeric:tabular-nums;
       line-height:1; margin:6px 0; }
.hero { display:flex; gap:22px; align-items:center; background:var(--sky);
        border:1px solid var(--rule); border-radius:8px; padding:20px; position:relative;
        overflow:hidden; margin-bottom:16px; }
.hero > * { position:relative; z-index:1; }
.bar { height:10px; background:var(--track); border-radius:2px; overflow:hidden; margin-top:12px; }
.bar span { display:block; height:100%; background:var(--accent);
   background-image:linear-gradient(90deg,transparent 0 6px,rgba(255,255,255,.22) 6px 8px);
   background-size:8px 100%; animation:crawl 1.1s linear infinite; }
@keyframes crawl { to { background-position:8px 0; } }
.tabs { display:flex; gap:6px; margin-bottom:14px; }
.tab { background:transparent; color:var(--ink2); border:1px solid var(--rule);
       padding:7px 14px; font-size:13px; }
.tab.on { background:var(--accent); color:var(--bg); border-color:var(--accent); }
table.preview td, table.preview th { white-space:nowrap; }
table.preview td.cellv { max-width:320px; overflow:hidden; text-overflow:ellipsis; }
table.models td { vertical-align:middle; }
tr.click { cursor:pointer; }
tr.click:hover td { background:var(--accent-soft); }
td.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.moon-xs { width:34px; height:34px; }
.moon-xs .px-void, .moon-xs .crisp { shape-rendering:crispEdges; }
.moon-xs .px-dark { fill:var(--moon-dark); }
.moon-xs .px-lit { fill:var(--moon-lit); }
.moon-xs .bloom { opacity:.8; }
.moon-xs .bloom .px-lit { fill:var(--moon-bloom); }
table.kv td { white-space:normal; }
table.kv td.k { color:var(--ink3); width:190px; font-size:12px; text-transform:uppercase;
                letter-spacing:.04em; }
table.kv td.money { font-weight:600; color:var(--warn); }
.banner { border-left:3px solid var(--accent); background:var(--panel); padding:10px 14px;
          border-radius:0 6px 6px 0; margin-bottom:12px; font-size:14px; }
.banner.stale { border-left-color:var(--fail); }
.dist-h { display:flex; justify-content:space-between; align-items:baseline; gap:12px;
           margin-bottom:8px; }
.dist { display:grid; grid-template-columns:minmax(90px,190px) 1fr 52px 68px; gap:10px;
        align-items:center; font-size:13px; padding:2px 0; }
.dist .k { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:var(--ink2); }
.dist .track { background:var(--track); border-radius:2px; height:14px; overflow:hidden; }
.dist .track i { display:block; height:100%; background:var(--accent); border-radius:2px;
                 animation:grow .5s ease-out both; transform-origin:left; }
@keyframes grow { from { transform:scaleX(0); } }
.dist .v { text-align:right; font-variant-numeric:tabular-nums; font-weight:600; }
.dist .n { text-align:right; font-variant-numeric:tabular-nums; color:var(--ink3);
           font-size:12px; }
pre { font-family:ui-monospace,Menlo,Consolas,monospace; font-size:12px; white-space:pre-wrap;
      margin:0; color:var(--ink2); max-height:320px; overflow:auto; }

/* Workspace chrome and responsive flow. Tokens come from theme.py. */
.workspace { flex:1; min-width:0; }
.workspace-bar { min-height:78px; padding:16px clamp(22px,4vw,64px); border-bottom:1px solid var(--rule);
  display:flex; justify-content:space-between; gap:20px; align-items:center; background:var(--panel); }
.workspace-name { display:flex; align-items:center; gap:16px; min-width:0; }
.workspace-label, .eyebrow, .nav-label { font-size:10px; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color:var(--ink3); }
.workspace-label { padding-right:16px; border-right:1px solid var(--rule); }
.workspace-name b { font-size:13px; font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.eyebrow { color:var(--accent); margin-bottom:12px; }
.nav-label { margin:0 12px 12px; position:relative; z-index:1; }
.appearance { display:flex; align-items:center; gap:10px; flex:none; }
.appearance label { margin:0; font-size:10px; }
.appearance select { width:auto; font-size:12px; padding:7px 30px 7px 10px; }
.brand .moon-sm { width:44px; height:44px; }
.brand b { font-family:Fredoka,ui-rounded,sans-serif; }
.brand em { margin-top:3px; }
.step.active { box-shadow:inset 3px 0 var(--accent),0 2px 8px #00000006; }
.step .num, .step .tick { width:25px; height:25px; border-radius:8px; }
.step .lbl em { margin-top:4px; }
.step.active .lbl em { color:var(--ink2); }
.step:focus-visible, a:focus-visible, button:focus-visible, summary:focus-visible { outline:2px solid var(--accent); outline-offset:4px; }
.local-dot { display:inline-block; width:6px; height:6px; background:var(--accent); border-radius:50%; margin-right:7px; }
.foot p { margin:4px 0 12px; }
.version { font-family:ui-monospace,monospace; font-size:10px; }
.hero { border-radius:16px; padding:30px; }
.hero .big { font-size:44px; }
button { min-height:44px; transition:background .15s,box-shadow .15s; }
button:not([disabled]):hover { box-shadow:0 3px 12px var(--accent-soft); }
button.ghost { border-color:var(--rule); color:var(--ink); background:var(--panel); }
button.ghost:hover { border-color:var(--accent); }
button#stop { color:var(--fail); }
input[type="checkbox"] { width:17px; height:17px; accent-color:var(--accent); }
main h2 { margin-top:32px; }
main h3 { font-size:15px; font-weight:600; }
table { line-height:1.5; }
tbody tr:last-child td { border-bottom:0; }
td:not(.mono):not(.st):not(.num) { white-space:normal; overflow-wrap:anywhere; }
table.preview td { white-space:nowrap; }
.panel > h2:first-child { margin-top:0; }
.panel .row:last-child { margin-bottom:0; }
.panel:has(> table) { padding:12px; }
pre { line-height:1.8; }
.note { line-height:1.6; }
.skip-link { position:fixed; left:12px; top:-100px; padding:10px 18px; z-index:100; background:var(--panel); color:var(--ink); }
.skip-link:focus { top:12px; }
/* The intake is one generous surface, and it is the only one. */
main .dropbox { padding:42px 24px 30px; border:1px dashed var(--accent); border-radius:16px;
  background:radial-gradient(ellipse at 50% 0,var(--accent-soft),transparent 75%),var(--panel); }
main .dropbox-in { max-width:540px; }
main .dropbox-h { font-family:Fredoka,ui-rounded,sans-serif; font-size:25px; margin:0; }
main .dropbox-btns { margin:24px 0 20px; }
.file-formats { display:flex; justify-content:center; gap:8px; margin-bottom:18px; }
.file-formats span { font:10px/1.4 ui-monospace,monospace; color:var(--ink2); border:1px solid var(--rule); padding:4px 7px; border-radius:4px; }
@media (min-width:1600px) { main { padding-top:56px; } }
@media (max-width:1000px) {
  aside { width:214px; padding:24px 12px; }
  .step .lbl em { display:none; }
  .brand .moon-sm { width:32px; height:32px; }
  aside .brand b { font-size:14px; }
  aside .brand em { font-size:10px; }
  main { padding:30px 24px 60px; }
  .workspace-bar { padding:16px 24px; }
  .row { grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); }
}
@media (max-width:720px) {
  body { display:block; }
  aside { width:100%; height:auto; position:relative; border-right:0; border-bottom:1px solid var(--rule); padding:16px; overflow:visible; }
  aside .brand { margin:0 0 16px; }
  aside nav { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:4px; }
  aside .nav-label, aside .sep, aside .foot { display:none; }
  .step { flex-direction:column; align-items:center; gap:6px; padding:10px 2px; margin:0; }
  .step .lbl b { font-size:11px; }
  .step.active { box-shadow:inset 0 -2px var(--accent); }
  .step.side { position:absolute; right:16px; top:22px; padding:4px 10px; flex-direction:row; }
  .step.side .num { display:none; }
  .workspace-bar { min-height:64px; padding:12px 20px; }
  .workspace-label, .appearance label { display:none; }
  main { padding:28px 20px 50px; }
  .lede { font-size:14px; margin-bottom:24px; }
  .panel { padding:18px; }
  .row { grid-template-columns:1fr !important; gap:14px; }
  .hero { flex-wrap:wrap; padding:20px; gap:16px; }
  .hero .moon { width:100px; height:100px; }
  .dist { grid-template-columns:minmax(60px,1fr) 2fr 44px 50px; gap:6px; font-size:12px; }
  main .dropbox { padding:30px 16px 24px; }
}
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { animation:none !important; transition:none !important; } }

:root { color-scheme:light; }
:root[data-theme="dark"] { color-scheme:dark; }
@media (prefers-color-scheme:dark) { :root:not([data-theme="light"]) { color-scheme:dark; } }
"""

APP_CSS += r"""
.setup-grid { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
.setup-section { min-width:0; padding:26px; border:1px solid var(--rule);
  border-radius:14px; background:var(--panel); }
/* Four squares: Data, Model, Training, Machine. Only the advanced block
   spans, because it is a drawer rather than one of the four. */
.setup-advanced { grid-column:1 / -1; margin-top:20px; }
.setup-grid > .setup-section { display:flex; flex-direction:column; }
.setup-heading { display:flex; align-items:center; gap:14px; margin-bottom:24px; }
.setup-icon { display:grid; place-items:center; width:42px; height:42px; flex:none;
  border:1px solid var(--rule); border-radius:12px; background:var(--bg); color:var(--accent); }
.setup-icon svg { width:23px; height:23px; }
.setup-heading h2 { margin:0; text-transform:none; letter-spacing:-.02em; color:var(--ink);
  font-size:18px; line-height:1.3; }
.setup-heading p { margin:5px 0 0; color:var(--ink2); font-size:12px; line-height:1.5; }
.setup-fields { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:20px 18px; }
.setup-field { min-width:0; }
.field-label { position:relative; display:flex; align-items:center; gap:7px; margin-bottom:8px; }
.field-label label { margin:0; text-transform:none; letter-spacing:0; font-size:12px; color:var(--ink2); }
.field-help { display:inline-grid; place-items:center; width:20px; height:20px;
  min-width:20px; min-height:20px; max-width:20px; max-height:20px; aspect-ratio:1; flex:0 0 20px;
  border:1px solid var(--rule); border-radius:50%; background:transparent; color:var(--ink3);
  padding:0; font-family:Georgia,serif; font-size:13px; font-style:italic; line-height:1; }
.field-help:hover, .field-help[aria-expanded="true"] { color:var(--accent); border-color:var(--accent);
  background:var(--accent-soft); }
.field-help:focus-visible { outline:2px solid var(--accent); outline-offset:3px; }
.field-tip { display:none; position:absolute; top:100%; left:0; z-index:20; width:300px;
  max-width:min(300px,calc(100vw - 96px)); padding:14px 16px; border:1px solid var(--rule);
  border-radius:10px; background:var(--sky); color:var(--ink); font-size:13px; font-weight:400;
  line-height:1.6; box-shadow:0 10px 30px #0003; overflow-wrap:anywhere; }
.field-help[aria-expanded="true"] + .field-tip { display:block; }
.setup-fields > .setup-field:nth-child(even) .field-tip { left:auto; right:0; }
.setup-field input, .setup-field select { min-height:46px; border-radius:8px; }
.setup-field input:disabled { opacity:.5; }
.setup-model > .note { margin:8px 0 22px; }
/* The Data square. A summary when something is bound to the run, the intake
   when nothing is, and the rows themselves below the grid because the deepest
   surface in the app does not fit in a square. */
.setup-data { border-top:2px solid var(--accent); }
.data-facts { display:grid; grid-template-columns:auto 1fr; gap:10px 16px; margin:0;
  font-size:13px; align-items:baseline; }
.data-facts dt { color:var(--ink3); font-size:11px; text-transform:uppercase;
  letter-spacing:.05em; }
.data-facts dd { margin:0; min-width:0; overflow-wrap:anywhere; color:var(--ink); }
.data-facts dd.PASS, .data-facts dd.WARN, .data-facts dd.FAIL { font-weight:600; }
.data-actions { display:flex; align-items:center; justify-content:space-between; gap:12px;
  margin-top:auto; padding-top:22px; }
.data-actions a { color:var(--accent); font-size:13px; text-decoration:none; }
.data-actions button { padding:8px 14px; font-size:13px; }
.setup-data-empty .dropbox { margin:0; }
.setup-data-empty .dropbox-h { font-size:17px; }
.setup-data-empty .pixel-scene { width:96px; height:78px; margin-bottom:10px; }
.setup-data-empty .pixel-float { width:58px; height:58px; left:19px; top:8px; }
#dataset-detail:empty { display:none; }
#dataset-detail { margin-top:28px; scroll-margin-top:24px; }
.setup-advanced { padding:0; }
.setup-advanced > summary { display:flex; gap:14px; align-items:center; cursor:pointer;
  list-style:none; padding:20px 26px; border-radius:14px; }
.setup-advanced > summary::-webkit-details-marker { display:none; }
.setup-advanced > summary:focus-visible { outline:2px solid var(--accent); outline-offset:3px; }
.setup-advanced strong { font-size:14px; font-weight:600; }
.setup-advanced small { display:block; font-size:12px; color:var(--ink3); margin-top:3px; }
.setup-chevron { margin-left:auto; font-size:20px; color:var(--ink3); }
.setup-advanced[open] .setup-chevron { transform:rotate(180deg); }
.setup-advanced .setup-fields { padding:4px 26px 26px; }
.setup-save { display:flex; align-items:center; flex-wrap:wrap; gap:12px 24px; margin:28px 0; }
.setup-save > div { flex:1; }
.setup-save strong { font-size:15px; }
.setup-save p { margin:3px 0 0; color:var(--ink3); font-size:12px; }
.setup-save button { min-width:170px; display:flex; justify-content:space-between; gap:24px;
  border-radius:9px; }
.setup-save #saved { flex-basis:100%; }
.setup-save #saved:empty { display:none; }
.inline-info { display:inline-grid; place-items:center; border:1px solid var(--ink3);
  border-radius:50%; width:16px; height:16px; font:italic 12px Georgia,serif; }
@media (max-width:1100px) { .setup-grid { grid-template-columns:1fr; } }
@media (max-width:540px) {
  .setup-section { padding:20px; }
  .setup-fields { grid-template-columns:1fr; gap:16px; }
  .setup-fields > .setup-field:nth-child(even) .field-tip { left:0; right:auto; }
  .setup-heading { align-items:flex-start; }
  .setup-dataset { flex-wrap:wrap; }
  .setup-dataset a { margin-left:17px; }
  .setup-advanced { padding:0; }
  .setup-advanced > summary { padding:20px; }
  .setup-advanced .setup-fields { padding:0 20px 20px; }
  .setup-save > div, .setup-save button { flex-basis:100%; }
}
"""

APP_CSS += r"""
.flight-options { display:grid; grid-template-columns:1fr 1fr; gap:22px; }
.flight-option { position:relative; padding:30px; border:1px solid var(--rule); border-radius:16px;
  background:var(--panel); display:flex; flex-direction:column; align-items:flex-start; }
.flight-full { border-top:2px solid var(--accent); }
.flight-symbol { display:grid; place-items:center; width:48px; height:48px; color:var(--accent);
  background:var(--accent-soft); border-radius:13px; font-size:30px; line-height:1; margin-bottom:24px; }
.flight-tag { color:var(--ink3); font:10px/1.5 ui-monospace,monospace; letter-spacing:.15em; }
.flight-option h2, .after-empty h2, .training-idle h2 { font-size:24px; color:var(--ink);
  text-transform:none; letter-spacing:-.025em; margin:10px 0; }
.flight-option p { color:var(--ink2); font-size:14px; margin:0; max-width:36ch; }
.flight-option ul { padding:20px 0 24px; margin:0; list-style:none; color:var(--ink2); font-size:13px; }
.flight-option li { margin:8px 0; padding-left:18px; position:relative; }
.flight-option li::before { content:'·'; color:var(--accent); position:absolute; left:0; font-weight:bold; }
.flight-option button { width:100%; margin-top:auto; display:flex; justify-content:space-between;
  align-items:center; border-radius:8px; }
.workflow-status { display:flex; align-items:center; flex-wrap:wrap; gap:10px; padding:20px 4px;
  color:var(--ink3); font-size:12px; }
.workflow-status a { margin-left:auto; color:var(--accent); }
.workflow-link { display:inline-flex; align-items:center; justify-content:space-between; gap:28px;
  background:var(--accent); color:var(--bg); border-radius:8px; padding:12px 20px;
  font-size:14px; font-weight:600; text-decoration:none; }
.training-stage { display:grid; grid-template-columns:1fr 1.2fr; border:1px solid var(--rule);
  border-radius:18px; background:var(--panel); overflow:hidden; }
.moon-scene { position:relative; display:flex; flex-direction:column; justify-content:center;
  align-items:center; padding:28px 20px; min-height:330px; background:var(--sky);
  background-image:radial-gradient(ellipse at 50% 42%,var(--moon-glow),transparent 64%); }
.orbit-art { position:relative; width:230px; height:205px; }
.moon-pal { position:absolute; width:112px; height:112px; left:59px; top:37px;
  image-rendering:pixelated; filter:drop-shadow(0 0 20px var(--moon-glow)); }
.pal-body { fill:var(--moon-lit); }
.pal-shade { fill:var(--moon-bloom); opacity:.55; }
.pal-crater { fill:var(--sky); opacity:.16; }
.pal-eyes, .pal-smile { fill:var(--sky); }
.pal-eyes { transform-origin:17px 16px; }
.pal-cheeks { fill:var(--accent); opacity:.6; }
.moon-shadow { position:absolute; top:173px; left:80px; width:70px; height:8px;
  background:var(--moon-glow); border-radius:50%; }
.pixel-star { position:absolute; color:var(--accent); font-family:monospace; line-height:1; }
.star-one { left:22px; top:36px; font-size:18px; }
.star-two { right:20px; top:70px; font-size:14px; }
.star-three { right:46px; top:9px; font-size:22px; }
.star-four { left:30px; bottom:41px; font-size:12px; }
.scene-caption { text-align:center; }
.scene-caption p { color:var(--ink3); font-size:12px; margin:8px 0 0; }
/* The scene is alive in every state, the way every other moon in the app is.
   Idle drifts and blinks; running is the same moon moving with intent, and it
   still reads as running because the hop is bigger, faster and tilted and the
   tag turns accent. Stepped timing throughout, so a pixel moon moves in whole
   pixels rather than sliding between them. */
.moon-scene .moon-pal { animation:moon-drift 4.4s steps(8,end) infinite; }
.moon-scene .pal-eyes { animation:moon-blink 5.4s steps(1,end) infinite; }
.moon-scene .moon-shadow { animation:moon-drift-shadow 4.4s steps(8,end) infinite; }
.moon-scene .pixel-star { animation:pixel-twinkle 3.6s steps(3,end) infinite; }
.moon-scene .star-two { animation-delay:-.9s; }
.moon-scene .star-three { animation-delay:-1.8s; }
.moon-scene .star-four { animation-delay:-2.7s; }
.moon-scene[data-state="running"] .moon-pal { animation:moon-hop 3.2s steps(8,end) infinite; }
.moon-scene[data-state="running"] .pixel-star { animation-duration:2.4s; }
.moon-scene[data-state="running"] .moon-shadow { animation:moon-shadow 3.2s steps(8,end) infinite; }
.moon-scene[data-state="running"] .flight-tag { color:var(--accent); }
@keyframes moon-drift { 0%,100% { transform:translateY(0); } 50% { transform:translateY(-8px); } }
@keyframes moon-drift-shadow { 0%,100% { transform:scaleX(1); opacity:.6; } 50% { transform:scaleX(.86); opacity:.36; } }
@keyframes moon-hop { 0%,100% { transform:translateY(0) rotate(-4deg); } 50% { transform:translateY(-12px) rotate(4deg); } }
@keyframes moon-blink { 0%,43%,48%,100% { transform:scaleY(1); } 44%,47% { transform:scaleY(.15); } }
@keyframes pixel-twinkle { 0%,100% { opacity:.25; transform:scale(.8); } 50% { opacity:1; transform:scale(1.1); } }
@keyframes moon-shadow { 0%,100% { transform:scaleX(1); opacity:.7; } 50% { transform:scaleX(.7); opacity:.3; } }
.training-progress { min-width:0; display:flex; flex-direction:column; justify-content:center; padding:30px; }
.training-idle p { color:var(--ink2); font-size:14px; max-width:32ch; }
.training-idle a { color:var(--accent); font-size:13px; }
.training-progress .hero { background:transparent; border:0; padding:0; margin:0; flex-direction:column;
  align-items:flex-start; overflow:visible; }
.training-progress .hero > .sky { display:none; }
.training-progress .moon { width:76px; height:76px; }
.training-progress .moon .px-lit { animation:none; }
.training-progress .hero .big { font-size:clamp(24px,3vw,36px); overflow-wrap:anywhere; }
.training-controls { display:flex; align-items:center; flex-wrap:wrap; gap:12px; padding:22px 0 12px; }
.training-controls button { border-radius:8px; }
.training-controls .note { margin-left:auto; max-width:46ch; }
.activity-panel { margin-top:24px; border:1px solid var(--rule); background:var(--panel); border-radius:12px; }
.activity-panel summary { padding:18px 22px; cursor:pointer; font-size:14px; font-weight:600; }
.activity-panel summary .note { font-weight:400; margin-left:12px; }
.activity-panel pre { padding:0 22px 22px; }
.after-empty { border:1px solid var(--rule); border-radius:16px; background:var(--panel);
  padding:48px 32px; display:flex; flex-direction:column; align-items:center; text-align:center; }
.after-empty .flight-symbol { width:70px; height:70px; font-size:44px; border-radius:20px; }
.after-empty p { max-width:48ch; margin:0 0 28px; color:var(--ink2); }
.after-empty > a:last-child { margin-top:18px; color:var(--ink3); font-size:13px; }
.after-report > .hero { padding:30px; border-radius:16px; }
.after-metrics { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); padding:24px 0;
  border-top:1px solid var(--rule); border-bottom:1px solid var(--rule); gap:24px; }
.after-metrics > div + div { border-left:1px solid var(--rule); padding-left:24px; }
.after-metrics .big { overflow-wrap:anywhere; }
.receipt-panel { border-left:3px solid var(--accent); }
.after-next { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:24px; }
.after-next b { display:block; color:var(--ink); margin-bottom:8px; }
@media (max-width:1050px) {
  .training-stage { grid-template-columns:1fr 1fr; }
  .training-controls .note { margin-left:0; flex-basis:100%; }
  .after-metrics { grid-template-columns:1fr 1fr; }
  .after-metrics > div:nth-child(3) { border-left:0; padding-left:0; }
}
@media (max-width:700px) {
  .flight-options, .training-stage, .after-next { grid-template-columns:1fr; }
  .flight-option { padding:24px; }
  .moon-scene { min-height:270px; padding:16px; }
  .training-progress { padding:24px; }
  .training-progress .hero { flex-direction:row; align-items:center; }
  .activity-panel summary .note { display:block; margin:4px 0 0; }
  .after-next { gap:0; }
}
@media (prefers-reduced-motion:reduce) {
  .moon-scene *, .moon-scene *::before, .moon-scene *::after { animation:none !important; }
}
"""

APP_CSS += r"""
main { position:relative; }
.pixel-scene { position:relative; width:130px; height:104px; flex:none; margin:0 auto 20px; pointer-events:none; }
.pixel-float { width:78px; height:78px; position:absolute; left:26px; top:10px;
  animation:decorative-float 4s steps(8,end) infinite; }
.pixel-float svg { width:100%; height:100%; shape-rendering:crispEdges; }
.pixel-float .px-dark { fill:var(--moon-dark); }
.pixel-float .px-lit { fill:var(--moon-lit); }
.pixel-float .bloom { display:none; }
.pixel-spark { position:absolute; width:14px; height:14px; color:var(--accent);
  animation:pixel-twinkle 3s steps(3,end) infinite; }
.pixel-spark svg, .pixel-star svg { display:block; width:100%; height:100%; }
.spark-a { left:4px; top:22px; }
.spark-b { right:5px; top:54px; width:10px; height:10px; animation-delay:-1s; }
.spark-c { right:23px; top:2px; width:8px; height:8px; animation-delay:-2s; }
.pixel-star { width:16px; height:16px; }
.pixel-star.star-two, .pixel-star.star-four { width:10px; height:10px; }
.page-pixel-accent { position:absolute; right:clamp(22px,4vw,64px); top:28px; pointer-events:none; }
.page-pixel-accent .pixel-scene { width:100px; height:88px; margin:0; }
.page-pixel-accent .pixel-float { width:60px; height:60px; left:20px; }
.page-pixel-accent:not(:empty) ~ h1 { padding-right:112px; }
.page-pixel-accent:not(:empty) ~ .lede { padding-right:100px; }
.models-empty .pixel-scene, .after-empty .pixel-scene { width:180px; height:148px; margin-bottom:24px; }
.models-empty .pixel-float, .after-empty .pixel-float { width:110px; height:110px; left:35px; top:16px; }
.models-empty .spark-a, .after-empty .spark-a { top:40px; }
.models-empty .spark-b, .after-empty .spark-b { top:100px; right:12px; }
@keyframes decorative-float { 0%,100% { transform:translateY(0); } 50% { transform:translateY(-7px); } }
@media (max-width:700px) {
  .page-pixel-accent { top:24px; right:20px; }
  .page-pixel-accent .pixel-scene { width:64px; height:64px; }
  .page-pixel-accent .pixel-float { width:44px; height:44px; left:10px; }
  .page-pixel-accent .spark-a { width:8px; height:8px; left:0; top:15px; }
  .page-pixel-accent .spark-b { top:42px; right:0; width:7px; height:7px; }
  .page-pixel-accent:not(:empty) ~ h1 { padding-right:70px; }
  .page-pixel-accent:not(:empty) ~ .lede { padding-right:0; }
}
@media (prefers-reduced-motion:reduce) {
  .pixel-float, .pixel-spark { animation:none !important; }
}
"""

APP_CSS += r"""
.brand .pixel-scene { width:44px; height:44px; margin:0; }
.brand .pixel-float { width:44px; height:44px; left:0; top:0; }
.brand .pixel-spark { display:none; }
.feature-scene { position:relative; display:grid; place-items:center; width:100%; height:180px;
  background:radial-gradient(ellipse at center,var(--moon-glow),transparent 68%),var(--sky);
  overflow:hidden; border-radius:12px; flex:none; }
.feature-scene > svg { width:170px; height:150px; fill:var(--moon-lit); position:relative; z-index:1; }
.feature-scene .art-detail { fill:var(--moon-dark); }
.feature-scene .art-knob, .feature-scene .art-scan, .feature-scene .art-spark,
.feature-scene .art-stamp, .feature-scene .art-flame { fill:var(--accent); }
.scene-ground { position:absolute; width:80px; height:5px; bottom:18px; background:var(--moon-glow); }
.scene-check .art-scan { animation:scan-plan 3.2s steps(12,end) infinite; }
.scene-prove .art-rocket { animation:rocket-hover 2.8s steps(8,end) infinite; }
.scene-prove .art-flame { animation:rocket-fire .7s steps(2,end) infinite; transform-origin:40px 47px; }
.scene-setup .knob-a { animation:tune-control 4s steps(5,end) infinite; }
.scene-setup .knob-b { animation:tune-control 4s steps(5,end) -2s infinite reverse; }
.scene-setup .knob-c { animation:tune-control 5s steps(5,end) -1s infinite; }
.scene-after .art-receipt { animation:receipt-float 4s steps(8,end) infinite; }
.scene-after .art-stamp { animation:stamp-receipt 4s steps(1,end) infinite; }
.scene-library .art-books { animation:shelf-settle 5s steps(6,end) infinite; }
.feature-scene .art-spark { animation:pixel-twinkle 3s steps(3,end) infinite; transform-origin:center; }
.flight-option .feature-scene { margin-bottom:26px; }
.scene-card { display:grid; grid-template-columns:240px 1fr; align-items:center; gap:28px;
  border:1px solid var(--rule); border-radius:14px; overflow:hidden; background:var(--panel); margin-bottom:24px; }
.scene-card .feature-scene { border-radius:0; }
.scene-card > div:last-child { padding:20px 28px 20px 0; }
.scene-card h2 { color:var(--ink); text-transform:none; letter-spacing:-.02em; font-size:21px; margin:0 0 8px; }
.scene-card p { font-size:13px; color:var(--ink3); margin:0; }
.after-empty > .feature-scene { max-width:300px; margin-bottom:26px; }
@keyframes scan-plan { 0%,100% { transform:translateY(0); opacity:.4; } 50% { transform:translateY(34px); opacity:1; } }
@keyframes rocket-hover { 0%,100% { transform:translateY(3px); } 50% { transform:translateY(-5px); } }
@keyframes rocket-fire { 0%,100% { transform:scaleY(.7); } 50% { transform:scaleY(1); } }
@keyframes tune-control { 0%,100% { transform:translateX(-5px); } 50% { transform:translateX(5px); } }
@keyframes receipt-float { 0%,100% { transform:translateY(2px); } 50% { transform:translateY(-3px); } }
@keyframes stamp-receipt { 0%,20% { opacity:.2; } 25%,100% { opacity:1; } }
@keyframes shelf-settle { 0%,100% { transform:translateY(0); } 40% { transform:translateY(-4px); } 60% { transform:translateY(0); } }
@media (max-width:700px) {
  .scene-card { grid-template-columns:1fr; gap:0; }
  .scene-card > div:last-child { padding:22px; }
}
@media (prefers-reduced-motion:reduce) { .feature-scene * { animation:none !important; } }
"""

THEME_INIT = r"""
(() => {
  let theme = 'system';
  try { theme = localStorage.getItem('mdt.appearance') || 'system'; } catch (error) { /* Storage may be disabled. */ }
  if (theme === 'light' || theme === 'dark') document.documentElement.dataset.theme = theme;
})();
"""

THEME_SCRIPT = r"""
(() => {
  const control = document.getElementById('appearance');
  control.value = document.documentElement.dataset.theme || 'system';
  control.addEventListener('change', () => {
    const theme = control.value;
    if (theme === 'system') delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('mdt.appearance', theme); } catch (error) { /* Appearance still works for this page. */ }
  });
})();
"""

APP_CSS += r"""
/* The timeline. A summary is one decision; opening it shows what it was based on. */
.timeline { border:1px solid var(--rule); border-radius:12px; background:var(--panel);
            overflow:hidden; }
.ev + .ev { border-top:1px solid var(--rule); }
.ev > summary { display:flex; align-items:baseline; gap:12px; padding:12px 18px;
                cursor:pointer; list-style:none; font-size:13.5px; }
.ev > summary::-webkit-details-marker { display:none; }
.ev > summary:hover { background:var(--accent-soft); }
.ev-at { color:var(--ink3); font-size:12px; flex:none; width:56px;
         font-variant-numeric:tabular-nums; }
.ev-dot { flex:none; width:8px; height:8px; border-radius:50%; background:var(--ink3);
          align-self:center; }
.ev-warn .ev-dot { background:var(--warn); }
.ev-fail .ev-dot { background:var(--fail); }
.ev-what { flex:1; min-width:0; color:var(--ink); }
.ev-warn .ev-what, .ev-fail .ev-what { font-weight:600; }
.ev-step { flex:none; color:var(--ink3); font-size:12px; }
.ev-kind { flex:none; color:var(--ink3); font-size:11px; opacity:.75; }
.ev-body { padding:2px 18px 16px 86px; }
.ev-body .kv td.k { width:170px; }
@media (max-width:700px) {
  .ev > summary { flex-wrap:wrap; gap:8px 10px; }
  .ev-what { flex-basis:100%; order:3; }
  .ev-body { padding-left:18px; }
}
"""

APP_CSS += r"""
/* A diff. Two values and an arrow; the page never says which one is better. */
table.diff td { white-space:normal; }
.was { color:var(--ink3); }
.arrow { color:var(--ink3); margin:0 8px; }
.now { color:var(--ink); font-weight:600; }
.same { color:var(--ink2); }
.diff-heads { display:grid; grid-template-columns:1fr 1fr; gap:18px; margin-bottom:22px; }
.diff-heads > div { border:1px solid var(--rule); border-radius:10px; padding:16px 18px;
                    background:var(--panel); }
.diff-heads b { font-size:16px; }
tr.family td { background:var(--sky); padding-top:14px; padding-bottom:10px;
               border-bottom:1px solid var(--rule); font-size:13px; }
tr.family b { letter-spacing:-0.01em; }
.diff-heads p { margin:4px 0 0; }
/* Ancestry: a run, what it came from, and what came from it. */
.lineage { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-top:6px; }
.lin-node { border:1px solid var(--rule); border-radius:999px; padding:5px 14px; font-size:13px; }
.lin-node a { color:var(--accent); text-decoration:none; }
.lin-node.here { background:var(--accent); color:var(--bg); border-color:var(--accent);
                 font-weight:600; }
.lin-node.child { border-style:dashed; }
.lin-link { color:var(--ink3); }
.compare-list { display:flex; flex-wrap:wrap; gap:8px; margin-top:6px; }
.ghost-link { display:inline-flex; gap:8px; align-items:baseline; border:1px solid var(--rule);
              border-radius:8px; padding:8px 14px; font-size:13px; color:var(--accent);
              text-decoration:none; }
.ghost-link:hover { background:var(--accent-soft); }
@media (max-width:700px) { .diff-heads { grid-template-columns:1fr; } }
"""

APP_CSS += r"""
/* The footer, and the three notices it opens. */
.site-foot { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
  gap:12px 24px; margin-top:64px; padding-top:22px; border-top:1px solid var(--rule); }
.foot-links { display:flex; flex-wrap:wrap; gap:4px; }
button.linky { background:none; border:0; padding:6px 10px; color:var(--ink3);
  font-size:12px; font-weight:500; cursor:pointer; border-radius:6px; }
button.linky:hover { color:var(--accent); background:var(--accent-soft); }
button.linky:focus-visible { outline:2px solid var(--accent); outline-offset:1px; }
dialog.notice { border:1px solid var(--rule); border-radius:16px; background:var(--panel);
  color:var(--ink); padding:0; max-width:min(660px,92vw); width:100%; }
dialog.notice::backdrop { background:#0009; }
.notice-in { padding:30px 34px 26px; max-height:78vh; overflow-y:auto; }
.notice-body h3 { font-family:Fredoka,ui-rounded,sans-serif; font-size:24px; margin:0 0 16px;
  letter-spacing:-.03em; }
.notice-body h3:focus-visible { outline:none; }
.notice-body h4 { font-size:12px; text-transform:uppercase; letter-spacing:.07em;
  color:var(--ink2); margin:24px 0 6px; }
.notice-body p { color:var(--ink2); font-size:13.5px; line-height:1.65; margin:0 0 12px; }
.notice-body b { color:var(--ink); }
.notice-body code { font-family:ui-monospace,Menlo,Consolas,monospace; font-size:12.5px;
  background:var(--sky); padding:1px 5px; border-radius:4px; }
.notice-in form { margin-top:24px; }
/* The dataset sheet: the same dialog, wider, because a row editor needs room. */
dialog.sheet { max-width:min(1040px,94vw); }
.sheet-tabs { display:flex; gap:6px; margin-bottom:22px; }
.sheet-tabs .tab { background:transparent; color:var(--ink2); border:1px solid var(--rule);
  padding:7px 16px; font-size:13px; border-radius:6px; cursor:pointer; }
.sheet-tabs .tab.on { background:var(--accent); color:var(--bg); border-color:var(--accent); }
.sheet-panel h3 { font-family:Fredoka,ui-rounded,sans-serif; font-size:22px; margin:0 0 4px;
  letter-spacing:-.03em; }
.sheet-panel h4 { font-size:12px; text-transform:uppercase; letter-spacing:.07em;
  color:var(--ink2); margin:26px 0 8px; }
.sheet-panel > .panel:first-of-type { margin-top:14px; }
.data-busy { margin:14px 0 0; min-height:1.2em; }
.data-busy:empty { display:none; }
.data-actions { flex-wrap:wrap; }
.data-actions button { padding:9px 15px; font-size:13px; }
/* The Guide. */
.guide-grid { display:grid; grid-template-columns:1fr 1fr; gap:20px; margin-bottom:20px; }
.guide-grid .panel { margin:0; padding:26px; border-radius:14px; }
.guide-grid h2 { margin:0 0 14px; }
.guide-grid p { color:var(--ink2); font-size:13.5px; line-height:1.65; }
.guide-grid pre { background:var(--sky); padding:14px 16px; border-radius:8px; margin:0 0 12px; }
.guide-list { margin:0; }
.guide-list dt { font-size:13px; font-weight:600; color:var(--ink); margin-top:14px; }
.guide-list dt:first-child { margin-top:0; }
.guide-list dd { margin:4px 0 0; color:var(--ink2); font-size:13px; line-height:1.6; }
@media (max-width:900px) {
  .guide-grid { grid-template-columns:1fr; }
  .site-foot { margin-top:44px; }
}
"""

# The loss chart, from the module that draws it. One definition, so the picture
# during the run and the picture in the receipt cannot style differently.
from .dashboard import CHART_CSS  # noqa: E402

APP_CSS += CHART_CSS

APP_CSS += r"""
/* The step stream, as it reads in a shell. */
.term-wrap { border:1px solid var(--rule); border-radius:12px; background:var(--sky);
  overflow:hidden; }
.term { margin:0; padding:16px 18px; max-height:300px; overflow:auto;
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:12px; line-height:1.75; color:var(--ink2); white-space:pre;
  font-variant-numeric:tabular-nums; }
.term::-webkit-scrollbar { width:10px; height:10px; }
.term::-webkit-scrollbar-thumb { background:var(--rule); border-radius:6px; }
"""

APP_CSS += r"""
/* An unstable run. The colour is a measurement, not a mood: run_health says
   which threshold it crossed and by how much, and the text says so too. */
.moon-scene[data-health="unstable"] { background-image:radial-gradient(ellipse at 50% 42%,
  color-mix(in srgb, var(--fail) 26%, transparent), transparent 64%); }
.moon-scene[data-health="unstable"] .pal-body { fill:var(--fail); }
.moon-scene[data-health="unstable"] .pal-shade { fill:var(--fail); opacity:.35; }
.moon-scene[data-health="unstable"] .pal-cheeks { fill:var(--bg); opacity:.5; }
.moon-scene[data-health="unstable"] .moon-shadow { background:var(--fail); }
.moon-scene[data-health="unstable"] .pixel-star { color:var(--fail); }
.moon-scene[data-health="unstable"] .moon-pal { animation:moon-panic .5s steps(4,end) infinite; }
@keyframes moon-panic { 0%,100% { transform:translate(0,0) rotate(-6deg); }
                        25% { transform:translate(-3px,-2px) rotate(5deg); }
                        50% { transform:translate(3px,2px) rotate(-4deg); }
                        75% { transform:translate(-2px,3px) rotate(6deg); } }
.moon-why { color:var(--fail); font-size:12px; font-weight:600; margin:8px 0 0;
            text-transform:uppercase; letter-spacing:.05em; }
.moon-why:empty { display:none; }
"""

APP_CSS += r"""
/* Numbers side by side. `dl.stats` had no rule at all, so four of them
   rendered as four stacked blocks down the page. */
.kpis, .after-metrics { display:grid; grid-template-columns:repeat(4,minmax(0,1fr));
  gap:1px; background:var(--rule); border:1px solid var(--rule); border-radius:12px;
  overflow:hidden; margin:0 0 22px; }
.kpi { background:var(--panel); padding:18px 20px; display:flex; flex-direction:column;
  gap:5px; min-width:0; }
.kpi-label { font-size:11px; text-transform:uppercase; letter-spacing:.06em;
  color:var(--ink3); }
.kpi-value { font-size:26px; font-weight:600; letter-spacing:-.02em; color:var(--ink);
  font-variant-numeric:tabular-nums; overflow-wrap:anywhere; line-height:1.15; }
.kpi-note { font-size:11.5px; color:var(--ink3); }
.verdict-line { margin:0 0 26px; font-size:13.5px; }
@media (max-width:820px) { .kpis, .after-metrics { grid-template-columns:1fr 1fr; } }
"""

APP_CSS += r"""
/* What a run was for, and whether it did anything. */
.tag { display:inline-block; margin-left:8px; padding:2px 8px; border-radius:999px;
  border:1px solid var(--rule); font-size:10.5px; text-transform:uppercase;
  letter-spacing:.05em; color:var(--ink2); vertical-align:middle; }
.tag-none { border-color:var(--warn); color:var(--warn); }
.row-note { display:block; margin-top:3px; font-size:12px; color:var(--ink3);
  white-space:normal; max-width:46ch; }
"""

APP_CSS += r"""
/* The run page: a ticker, a moon beside the graphs, and a terminal. */
.ticker { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:1px;
  background:var(--rule); border:1px solid var(--rule); border-radius:12px;
  overflow:hidden; margin:0 0 20px; }
.ticker:empty { display:none; }
.ticker .kpi-value { font-size:22px; }
.run-stage { display:grid; grid-template-columns:300px 1fr; gap:20px; align-items:stretch;
  margin-bottom:20px; }
.run-stage .moon-scene { min-height:0; border:1px solid var(--rule); border-radius:14px; }
.run-charts { min-width:0; display:flex; flex-direction:column; justify-content:center;
  gap:14px; border:1px solid var(--rule); border-radius:14px; background:var(--panel);
  padding:18px; overflow-x:auto; }
.run-charts:empty::after { content:"No loss reported yet."; color:var(--ink3);
  font-size:13px; }
.run-controls { display:flex; align-items:center; gap:16px; margin-top:20px; }
button.danger { background:var(--fail); color:var(--bg); }
button.danger[disabled] { opacity:.35; }
@media (max-width:900px) {
  .ticker { grid-template-columns:repeat(3,minmax(0,1fr)); }
  .run-stage { grid-template-columns:1fr; }
}
"""
