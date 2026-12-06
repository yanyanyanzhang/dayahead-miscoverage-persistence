"""Common style for all figures of the manuscript.

Palette: the ten colours of "科研配色方案" (SW), plus two deeper line tones of the palest hues (LINE).
Colour carries one meaning across the paper. Neutral greys are used only for axes, text, reference
lines and the background cloud of settings. The paper never uses high-saturation colours.
"""
import matplotlib as mpl

# ---------------------------------------------------------------- swatches
# The ten colours of the paper's palette ("科研配色方案"). Fills, bands and thick marks use them unchanged.
SW = {
    "fog_pink": "#FCE8E6", "coral_pink": "#FFC6BC", "light_rose": "#F8B9B8",
    "cloud_blue": "#D6DFEF", "ice_blue": "#A5CDE2", "lake_blue": "#5FA3CB",
    "sky_blue": "#668FCA", "lavender": "#C9CEFE", "sea_blue": "#66A8CD",
    "deep_sea": "#006BAD",
    "navy_text": "#1B2A41",
}
# The two palest hues disappear as thin lines and small markers on white, so these two carry the same
# hue one step deeper, with low saturation. Everything else that is not neutral comes from SW.
LINE = {"coral": "#EB8A86", "lavender": "#9CA3EA"}

# ---------------------------------------------------------------- methods
METHOD = {
    #  key                 colour             marker  linestyle  label
    "aci":            dict(c=SW["deep_sea"],   m="s", ls="-",  label="ACI"),
    "agaci":          dict(c=SW["sea_blue"],   m="^", ls="--", label="AgACI"),
    "raw":            dict(c="#C8C8C8",        m="x", ls=":",  label="Raw quantiles"),
    "hour":           dict(c=SW["lake_blue"],  m="o", ls="-",  label="Hour-only"),
    "shared":         dict(c=SW["sky_blue"],   m="s", ls="-",  label="Shared intercept"),
    "state":          dict(c=SW["light_rose"], m="D", ls="-",  label="State terms"),
    "shared_state":   dict(c=LINE["coral"],    m="^", ls="-",  label="Shared + state terms"),
    "mgoqt":          dict(c=LINE["lavender"], m="v", ls="-",  label="MG-OQT"),
}
# keys used in the project code -> keys above
CODE2KEY = {
    "aci_asym": "aci", "agaci": "agaci", "raw": "raw",
    "oqt_hour_tuned": "hour", "hour": "hour",
    "oqt_shared": "shared", "shared": "shared",
    "main[G_D]": "state", "gd": "state",
    "oqt_nested": "shared_state", "nested": "shared_state",
    "main[G_D+G_L]": "mgoqt",
}

# ---------------------------------------------------------------- markets
MARKET = {
    "DE": dict(c=SW["deep_sea"],   ls="-",  label="Germany"),
    "ES": dict(c=LINE["coral"],    ls="--", label="Spain"),
    "FR": dict(c=LINE["lavender"], ls="-.", label="France"),
}

# ---------------------------------------------------------------- other roles
SIDE = {"below": SW["ice_blue"], "above": SW["light_rose"]}   # below lower / above upper bound
SHADE = SW["cloud_blue"]                                     # background periods, low-n windows
GRID = "#E6E6E6"
REF = "#7A7A7A"                                              # reference lines (90 %, 0, targets)
DIVERGING = [SW["deep_sea"], SW["ice_blue"], SW["fog_pink"], SW["coral_pink"], SW["light_rose"]]

TEXT_WIDTH_IN = 6.30          # A4 with 2.5-cm margins: figures are drawn at their printed size
FONT_PT = 8.0


def setup():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": FONT_PT, "mathtext.fontset": "dejavusans",
        "axes.titlesize": FONT_PT + 0.5, "axes.labelsize": FONT_PT, "axes.edgecolor": "#444444",
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "xtick.labelsize": FONT_PT - 0.5, "ytick.labelsize": FONT_PT - 0.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "legend.fontsize": FONT_PT - 0.5, "legend.frameon": False,
        "lines.linewidth": 1.3, "lines.markersize": 4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "figure.dpi": 150,
    })


def panel_label(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=FONT_PT + 1,
            fontweight="bold", va="bottom", ha="left")


def style_of(code_key):
    return METHOD[CODE2KEY.get(code_key, code_key)]


def save(fig, path_stem):
    """Vector PDF for the journal, 600-dpi PNG for the Word draft."""
    fig.savefig(f"{path_stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{path_stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)


def title(ax, letter, text=""):
    """Panel letter and title in one left-aligned line (avoids letter/title collisions)."""
    ax.set_title(f"({letter})  {text}".rstrip(), loc="left", fontsize=FONT_PT + 0.3)
