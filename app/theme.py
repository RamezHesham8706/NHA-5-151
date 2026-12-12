"""Two themes for the Verdict page: Night Field and Day Field.

Night Field is the design Ramez approved: a star field behind everything, the
horizon of the Delta low in the frame, and farmland parcels faded in above it.
Day Field is the same page at noon: a warm paper ground, a pale sky, the same
horizon and the same parcels, with the greens and the amber darkened enough to
stay readable on light.

Both themes style the same components with the same class names, so switching
the theme never changes the layout, only the palette and the atmosphere. Every
text/background pair used for body copy clears WCAG AA (4.5:1); the muted
"ink 3" is used only for meta lines, and is a shade brighter than the design
spec's #6D7E8D so that those lines still clear AA on the night ground.
"""

import random
from string import Template

NIGHT = dict(
    key="night",
    label="Night",
    other="Day",
    scheme="dark",
    base="#05080F",
    panel="rgba(255,255,255,0.055)",
    panel_soft="rgba(255,255,255,0.030)",
    panel_solid="#0A1119",
    hair="rgba(255,255,255,0.09)",
    hair_soft="rgba(255,255,255,0.06)",
    ink="#EAF1F7",
    ink2="#A6B6C4",
    ink3="#8A9AA8",
    canopy="#4BE0A6",
    canopy_deep="#0B2B22",
    canopy_dim="#2C8F6C",
    harvest="#F0B45E",
    harvest_dim="#7A5327",
    chip="rgba(75,224,166,0.10)",
    chip_line="rgba(75,224,166,0.26)",
    warn="rgba(240,180,94,0.10)",
    warn_line="rgba(240,180,94,0.30)",
    track="rgba(255,255,255,0.07)",
    track_mid="rgba(255,255,255,0.18)",
    bar="#C7D2CB",
    shadow="0 24px 60px -46px rgba(0,0,0,0.95)",
    field_ink="#F4FBF7",
    band="#0A1119",
    field_bg="#0F1822",
    field_line="rgba(255,255,255,0.16)",
    field_text="#F2F8FC",
    field_ph="#9FB2C0",
    sky="linear-gradient(180deg,#05080F 0%,#061110 58%,#071A16 100%)",
    stars=True,
    sun=False,
    horizon="rgba(75,224,166,0.50)",
    horizon_glow="rgba(75,224,166,0.13)",
    field="rgba(75,224,166,0.20)",
    field_fill="rgba(11,43,34,0.55)",
    popover="#0B1219",
)

DAY = dict(
    key="day",
    label="Day",
    other="Night",
    scheme="light",
    base="#F4EFE4",
    panel="rgba(255,255,255,0.74)",
    panel_soft="rgba(255,255,255,0.55)",
    panel_solid="#FFFDF8",
    hair="#E2D9C8",
    hair_soft="#EDE6D8",
    ink="#16241F",
    ink2="#44534C",
    ink3="#66756E",
    canopy="#0F6B4F",
    canopy_deep="#E7F4EE",
    canopy_dim="#2F9E76",
    harvest="#8A5312",
    harvest_dim="#B07A2A",
    chip="#E9F5EF",
    chip_line="#CBE6DA",
    warn="#FBF0DF",
    warn_line="#EBD6B6",
    track="#E9E2D3",
    track_mid="#CFC6B2",
    bar="#C3D3CB",
    shadow="0 20px 44px -38px rgba(22,36,31,0.45)",
    field_ink="#12201B",
    band="#FFFDF8",
    field_bg="#FFFFFF",
    field_line="#DCD3C1",
    field_text="#16241F",
    field_ph="#5A6A63",
    sky="linear-gradient(180deg,#E9F1F5 0%,#F4EFE4 52%,#F1EADA 100%)",
    stars=False,
    sun=True,
    horizon="rgba(15,107,79,0.30)",
    horizon_glow="rgba(70,160,120,0.10)",
    field="rgba(15,107,79,0.18)",
    field_fill="rgba(120,160,120,0.07)",
    popover="#FFFFFF",
)

THEMES = {"night": NIGHT, "day": DAY}


def _stars(count=150, seed=11):
    """Fixed star field: same sky every load, no animation."""
    rng = random.Random(seed)
    parts = []
    for _ in range(count):
        x = rng.uniform(0, 1600)
        y = rng.uniform(0, 900)
        r = rng.choice([0.5, 0.6, 0.7, 0.9, 1.1])
        o = rng.uniform(0.25, 0.85)
        parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r}" fill="#EAF1F7" opacity="{o:.2f}"/>')
    return "".join(parts)


def _parcels(p, seed=5):
    """Farmland parcels in perspective, converging on a vanishing point."""
    rng = random.Random(seed)
    vx, vy = 800.0, 838.0
    out = []
    for i in range(12):
        spread = 120 + i * 150
        y = 842 + i * 6
        left = vx - spread - rng.uniform(0, 60)
        right = vx + spread + rng.uniform(0, 60)
        width = (right - left) * rng.uniform(0.26, 0.46)
        x0 = left + rng.uniform(0, (right - left) - width)
        top_w = width * 0.34
        top_x = vx + (x0 + width / 2 - vx) * 0.22
        out.append(
            f'<polygon points="{top_x:.0f},{vy:.0f} {top_x + top_w:.0f},{vy:.0f} '
            f'{x0 + width:.0f},{y:.0f} {x0:.0f},{y:.0f}" '
            f'fill="{p["field_fill"]}" stroke="{p["field"]}" stroke-width="1"/>'
        )
    return "".join(out)


def scene(theme_key):
    """The fixed atmosphere layer: sky, stars (night) or sun (day), horizon, fields."""
    p = THEMES[theme_key]
    sun = (
        f'<circle cx="1120" cy="150" r="210" fill="url(#sun)"/>'
        if p["sun"]
        else ""
    )
    return f"""
<div class="nx-scene" aria-hidden="true">
  <svg viewBox="0 0 1600 900" preserveAspectRatio="xMidYMax slice">
    <defs>
      <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="{p['base']}"/>
        <stop offset="100%" stop-color="{p['base'] if p['key'] == 'night' else '#F1EADA'}"/>
      </linearGradient>
      <radialGradient id="hor" cx="50%" cy="93%" r="55%">
        <stop offset="0%" stop-color="{p['horizon_glow']}"/>
        <stop offset="100%" stop-color="rgba(0,0,0,0)"/>
      </radialGradient>
      <radialGradient id="sun" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="rgba(255,236,198,0.85)"/>
        <stop offset="100%" stop-color="rgba(255,236,198,0)"/>
      </radialGradient>
    </defs>
    <rect width="1600" height="900" fill="url(#sky)"/>
    {sun}
    {_stars() if p['stars'] else ''}
    <rect width="1600" height="900" fill="url(#hor)"/>
    <line x1="0" y1="838" x2="1600" y2="838" stroke="{p['horizon']}" stroke-width="1.2"/>
    {_parcels(p)}
  </svg>
</div>
"""


CSS = Template("""
<style>
html, body, [class*="st-"], .stApp {
  font-family: Inter, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
body { background: $base; }
.stApp, [data-testid="stAppViewContainer"] { background: transparent !important; }
.stApp, .stApp * { color-scheme: $scheme; }
.nx-scene { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
.nx-scene svg { width: 100%; height: 100%; display: block; }
.block-container { position: relative; z-index: 1; padding: 0.3rem 2.6rem 0.4rem; max-width: 1480px; }
[data-testid="stVerticalBlock"] { gap: 1rem !important; }
[data-testid="stHorizontalBlock"] { gap: 1.25rem !important; }
[data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
header[data-testid="stHeader"], #MainMenu, footer { display: none; }
.stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2,
.stMarkdown span, .stMarkdown div { color: $ink; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color: $ink3 !important; }
.mono { font-variant-numeric: tabular-nums; }
.card { background: $panel; border: 1px solid $hair; border-radius: 18px;
  box-shadow: $shadow; backdrop-filter: blur(6px); }

/* header */
.hdr { display: flex; align-items: center; gap: 12px; padding: 6px 2px 2px; }
.hdr .logo { width: 26px; height: 26px; display: block; flex: none;
  box-shadow: 0 0 0 1px $hair; border-radius: 7px; }
.word { font-size: 14.5px; font-weight: 600; letter-spacing: -.01em; color: $ink; }
.sub { font-size: 11.5px; color: $ink3; }
.hdr .right { margin-left: auto; }
.status { height: 30px; padding: 0 13px; border-radius: 15px; background: $chip;
  color: $canopy; font-size: 11.5px; font-weight: 600; display: inline-flex;
  align-items: center; gap: 7px; border: 1px solid $chip_line; }
.status.warn { background: $warn; color: $harvest; border-color: $warn_line; }
.status i { width: 6px; height: 6px; border-radius: 50%; background: $canopy; }
.status.warn i { background: $harvest; }

/* hero */
.hero { padding: 14px 22px; display: flex; gap: 20px; }
.tilebox { width: 86px; flex: none; }
.tilebox img { width: 86px; height: 86px; border-radius: 12px; display: block;
  image-rendering: pixelated; border: 1px solid $hair; }
.tilebox .f { font-size: 11px; font-weight: 600; margin-top: 8px; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; color: $ink; }
.tilebox .m { font-size: 9px; color: $ink3; margin-top: 2px; }
.mid { flex: 1; min-width: 0; }
.eyebrow { font-size: 9.5px; font-weight: 700; letter-spacing: .16em; color: $harvest; }
.hero h1 { font-size: 28px; font-weight: 600; letter-spacing: -.03em; line-height: 1.05;
  margin: 6px 0 0; color: $ink; }
.hero h1.dash { color: $ink3; }
.line { font-size: 11.5px; color: $ink2; margin-top: 6px; }
.line b { color: $ink; font-weight: 600; }
.meter { margin-top: 11px; }
.mbar { position: relative; height: 10px; border-radius: 5px; background: $track; }
.mbar .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px;
  background: $canopy; }
.mbar .fill.soft { background: $harvest_dim; }
.mbar .tick { position: absolute; top: -4px; bottom: -4px; width: 2px; background: $harvest;
  border-radius: 1px; }
.mread { display: flex; align-items: baseline; gap: 8px; margin-top: 8px; font-size: 10px;
  color: $ink3; }
.mread .t { color: $harvest; font-weight: 600; }
.mread .end { margin-left: auto; }
.chips { display: flex; gap: 7px; margin-top: 10px; flex-wrap: wrap; }
.c1 { height: 24px; padding: 0 10px; border-radius: 12px; background: $chip;
  color: $canopy; font-size: 10.5px; font-weight: 600; display: inline-flex;
  align-items: center; gap: 5px; border: 1px solid $chip_line; }
.c1.alert { background: $warn; color: $harvest; border-color: $warn_line; }
.c1 i { width: 5px; height: 5px; border-radius: 50%; background: $canopy; }
.c1.alert i { background: $harvest; }
.c2 { height: 24px; padding: 0 10px; border-radius: 12px; border: 1px solid $hair;
  color: $ink2; font-size: 10.5px; display: inline-flex; align-items: center; }
.stats { width: 208px; flex: none; display: flex; flex-direction: column; gap: 7px; }
.stat { background: $panel_soft; border: 1px solid $hair_soft; border-radius: 11px;
  padding: 9px 13px; }
.stat b { font-size: 16.5px; font-weight: 600; letter-spacing: -.02em; color: $ink; }
.stat span { display: block; font-size: 10px; color: $ink3; margin-top: 1px; }

/* cards */
.pad { padding: 12px 22px; }
.ch { display: flex; align-items: baseline; margin-bottom: 7px; }
.ch h2 { font-size: 12.5px; font-weight: 600; margin: 0; color: $ink; }
.ch span { margin-left: auto; font-size: 10px; color: $ink3; }

/* sample reveal */
.reveal { display: flex; align-items: center; gap: 14px; padding: 11px 22px; }
.reveal .k { font-size: 9.5px; font-weight: 700; letter-spacing: .14em; color: $ink3; }
.reveal .v { font-size: 12px; color: $ink; font-weight: 600; }
.reveal .sep { width: 1px; height: 22px; background: $hair; }
.reveal .note { margin-left: auto; font-size: 10px; color: $ink3; }

/* band card */
.bh { display: flex; align-items: baseline; margin-bottom: 2px; }
.bh h2 { font-size: 13px; font-weight: 600; margin: 0; color: $ink; }
.bh .note { margin-left: auto; font-size: 10px; color: $ink3; }
.bh .note b { color: $ink2; font-weight: 600; }
.strip { display: flex; gap: 9px; margin-top: 9px; }
.bcell { flex: 1; min-width: 0; }
.bcell .v { font-size: 11.5px; font-weight: 600; margin-bottom: 5px; color: $ink; }
.bcell .sw { height: 22px; border-radius: 6px; border: 1px solid $hair; }
.bcell .n { font-size: 10.5px; font-weight: 600; margin-top: 6px; color: $ink; }
.bcell .d { font-size: 10.5px; color: $ink2; margin-top: 2px; white-space: nowrap; }

/* band profile */
.zrow { display: flex; align-items: center; gap: 10px; height: 19px; font-size: 11.5px;
  color: $ink2; }
.zrow .n { width: 40px; font-weight: 600; color: $ink; }
.zrow .lab { width: 132px; font-size: 10px; color: $ink3; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.ztrack { flex: 1; position: relative; height: 8px; background: $track; border-radius: 4px; }
.ztrack .mid { position: absolute; left: 50%; top: -3px; bottom: -3px; width: 1px;
  background: $track_mid; }
.ztrack i { position: absolute; top: 0; bottom: 0; border-radius: 4px; }
.ztrack i.pos { background: $canopy; }
.ztrack i.neg { background: $harvest; }
.zrow .v { width: 54px; text-align: right; font-weight: 600; color: $ink; }
.lg { margin-left: auto; display: flex; align-items: center; gap: 8px; font-size: 9.5px;
  color: $ink3; }
.legend { display: flex; align-items: center; gap: 10px; margin-top: 7px; font-size: 10px;
  color: $ink3; }
.legend .ramp { width: 130px; height: 7px; border-radius: 4px; border: 1px solid $hair; }
.legend .ord { margin-left: auto; }

/* probabilities */
.prow { display: flex; align-items: center; gap: 11px; height: 14px; font-size: 11.5px;
  color: $ink2; }
.prow .n { width: 172px; }
.prow .b { flex: 1; height: 6px; background: $track; border-radius: 3px; overflow: hidden; }
.prow .b i { display: block; height: 100%; background: $bar; }
.prow .v { width: 44px; text-align: right; font-size: 11px; color: $ink3; }
.prow.top { background: $chip; margin: -2px -10px; padding: 2px 10px; border-radius: 7px; }
.prow.top .n { font-weight: 600; color: $canopy; }
.prow.top .b i { background: $canopy; }
.prow.top .v { color: $canopy; font-weight: 600; }

/* monitoring */
.mrow { display: flex; font-size: 11px; color: $ink2; padding: 5px 0;
  border-bottom: 1px solid $hair_soft; }
.mrow b { margin-left: auto; font-weight: 600; color: $ink; }
.alert { margin-top: 12px; background: $warn; border: 1px solid $warn_line; border-radius: 10px;
  padding: 8px 11px; display: flex; gap: 9px; align-items: center; }
.alert .tag { background: $harvest; color: $base; font-size: 9px; font-weight: 700;
  letter-spacing: .06em; padding: 3px 6px; border-radius: 5px; flex: none; }
.alert .tx { font-size: 10.5px; color: $ink2; }
.recent { display: flex; align-items: flex-end; gap: 5px; height: 22px; margin-top: 9px; }
.recent i { flex: 1; background: $bar; border-radius: 1px; }
.recent i.lo { background: $harvest_dim; }

/* reference strip */
.rhead { display: flex; align-items: baseline; margin-bottom: 6px; }
.rhead .l { font-size: 10px; font-weight: 600; letter-spacing: .14em; color: $ink3; }
.rhead .r { margin-left: auto; font-size: 10px; color: $ink3; }
.rrow { display: flex; justify-content: space-between; gap: 4px; }
.rtile { width: 34px; }
.rtile img { width: 34px; height: 34px; border-radius: 4px; display: block;
  image-rendering: pixelated; border: 1px solid $hair; opacity: .92; }
.rtile span { display: block; font-size: 7.2px; letter-spacing: -.01em; white-space: nowrap;
  color: $ink3; margin-top: 3px; line-height: 1.15; }
.rtile.on img { border: 2px solid $canopy; opacity: 1; }
.rtile.on span { color: $canopy; font-weight: 600; }

.foot { text-align: center; font-size: 10.5px; color: $ink3; padding: 0; }
.foot b { color: $ink2; font-weight: 600; }
.empty { padding: 34px 24px; text-align: center; }
.empty h2 { font-size: 15px; font-weight: 600; margin: 0 0 6px; color: $ink; }
.empty p { font-size: 11.5px; color: $ink3; margin: 0; }
.placeholder { width: 82px; height: 82px; border-radius: 12px; border: 1px dashed $hair;
  background: $panel_soft; display: flex; align-items: center; justify-content: center;
  text-align: center; font-size: 9px; color: $ink3; line-height: 1.3; padding: 8px; }
.dash { color: $ink3; font-weight: 600; }
.sw.blank { background: $panel_soft; border: 1px dashed $hair; }

/* widgets */
div[data-testid="stFileUploaderDropzone"] { padding: 5px 10px; border: 1px dashed $hair;
  border-radius: 12px; background: $panel_soft !important; min-height: 0; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: $canopy; }
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p { color: $ink3 !important; }
[data-testid="stFileChip"] { background: $panel_soft !important; }
[data-testid="stFileChip"] * { color: $ink !important; }
[data-testid="stFileChip"] svg { fill: $canopy !important; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"] {
  background: $chip !important; border-radius: 9px; padding: 4px 10px; min-width: 0; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"] span[data-testid="stIconMaterial"] {
  display: none; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"]::after {
  font-size: 11px; font-weight: 600; color: $canopy; white-space: nowrap; }
[data-testid="stFileUploaderDropzone"] [data-testid="stIconMaterial"] { display: none; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"]::after {
  content: "Browse files"; }
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"]) button[data-testid="stBaseButton-borderlessIcon"]::after {
  content: "Replace file"; }
div[data-testid="stFileUploaderDropzone"] span, div[data-testid="stFileUploaderDropzone"] small {
  font-size: 11px; color: $ink3; }
div[data-testid="stWidgetLabel"] p { font-size: 10px; letter-spacing: .12em;
  color: $ink3; font-weight: 600; }
[data-testid="stSelectbox"] div[data-baseweb="select"] > div { border-radius: 10px;
  border-color: $hair; background: $panel_soft !important; color: $ink !important;
  font-size: 12px; min-height: 38px; }
[data-testid="stSelectbox"] div[data-baseweb="select"] svg { fill: $ink2 !important; }
[data-testid="stSelectbox"] div[data-baseweb="select"] input { color: $ink !important; }
[data-baseweb="popover"] ul { background: $popover !important; }
[data-baseweb="popover"] li { color: $ink !important; }
[data-baseweb="popover"] li:hover { background: $chip !important; }
[data-testid="stExpander"] details { border: 1px solid $hair; border-radius: 12px;
  background: $panel_soft; }
[data-testid="stExpander"] summary p { font-size: 11.5px; color: $ink2; }
[data-testid="stTextInput"] input { border-radius: 10px; font-size: 12px; background: $panel_soft !important;
  color: $ink !important; -webkit-text-fill-color: $ink !important; border-color: $hair !important; }
/* uploader button reads as the design's pill, not Streamlit's default */
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {
  background: $chip !important; border: 1px solid $chip_line !important;
  color: $canopy !important; border-radius: 9px; padding: 4px 12px; min-height: 30px;
  box-shadow: none !important; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] div[data-testid="stMarkdownContainer"] p {
  display: none; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::after {
  content: "Browse files"; font-size: 11px; font-weight: 600; color: $canopy; }
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"]) button[data-testid="stBaseButton-secondary"]::after {
  content: "Replace file"; }
[data-testid="stFileUploaderDropzoneInstructions"]::before {
  content: "Drag and drop a tile ·"; color: $ink2; font-weight: 600; margin-right: 6px; }
[data-testid="stFileUploaderDropzoneInstructions"] { white-space: nowrap; }
/* theme switch */
.st-key-theme_toggle button {
  width: 100%; min-height: 30px; padding: 0 12px; border-radius: 15px;
  background: $panel_soft !important; border: 1px solid $hair !important;
  color: $ink2 !important; font-size: 11px !important; font-weight: 600 !important;
  box-shadow: none !important; }
.st-key-theme_toggle button:hover { border-color: $canopy !important; color: $canopy !important; }
.st-key-theme_toggle button p { font-size: 11px !important; font-weight: 600 !important;
  color: inherit !important; }
/* sample picker */
.st-key-sample_pick div[data-baseweb="select"] > div { min-height: 40px; }
/* control band: one surface with the page, follows the active theme */
.st-key-controlband {
  background: $band !important;
  border: 1px solid $hair;
  border-radius: 16px;
  padding: 10px 12px 4px;
  box-shadow: $shadow;
}
.st-key-controlband [data-testid="stWidgetLabel"] p { color: $ink2 !important; }
.st-key-controlband [data-testid="stWidgetLabel"] svg { color: $ink3 !important; fill: $ink3 !important; }
.st-key-controlband [data-testid="stFileUploaderDropzone"] {
  background: $field_bg !important;
  border: 1px dashed $field_line !important;
  border-radius: 12px;
  padding: 6px 10px;
}
.st-key-controlband [data-testid="stFileUploaderDropzone"]:hover {
  border-color: $canopy !important;
}
.st-key-controlband [data-testid="stFileUploaderDropzoneInstructions"] * {
  color: $field_ph !important;
}
.st-key-controlband [data-testid="stFileUploaderDropzoneInstructions"]::before {
  color: $field_text !important;
}
.st-key-controlband [data-testid="stFileChip"] { background: $panel_soft !important; }
.st-key-controlband [data-testid="stFileChip"] * { color: $field_text !important; }
.st-key-controlband [data-testid="stSelectbox"] [class*="react-aria-ComboBox"] > div {
  background: $field_bg !important;
  border: 1px solid $field_line !important;
  border-radius: 10px;
  color: $field_text !important;
}
.st-key-controlband [data-testid="stSelectbox"] [class*="react-aria-ComboBox"] input,
.st-key-controlband [data-testid="stSelectbox"] [class*="react-aria-ComboBox"] button,
.st-key-controlband [data-testid="stSelectbox"] [class*="react-aria-ComboBox"] span {
  color: $field_text !important;
  background: transparent !important;
}
.st-key-controlband [data-testid="stSelectbox"] [class*="react-aria-ComboBox"] svg {
  fill: $ink2 !important;
  color: $ink2 !important;
}
[data-testid="stSelectboxVirtualDropdown"], [role="listbox"] {
  background: $popover !important;
  border: 1px solid $hair !important;
}
[role="option"] { color: $ink !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: $chip !important; }
.st-key-controlband [data-testid="stTextInput"] input {
  background: $field_bg !important;
  border: 1px solid $field_line !important;
  color: $field_text !important;
  -webkit-text-fill-color: $field_text !important;
}
.st-key-controlband [data-testid="stTextInput"] input::placeholder {
  color: $field_ph !important;
  opacity: 1 !important;
}
</style>
""")


def build_css(theme_key):
    palette = THEMES.get(theme_key, NIGHT)
    return CSS.substitute(palette)
