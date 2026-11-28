"""Shared UI helpers: asset loading and the top navigation bar."""
import re
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"

# @import must come first in a stylesheet, so it is prepended inside load_css.
FONTS = (
    "@import url('https://fonts.googleapis.com/css2?family=Nunito+Sans:wght@400;600;700;800"
    "&family=Source+Serif+4:ital,opsz,wght@0,8..60,600;0,8..60,700;1,8..60,500&display=swap');"
)

# (page key, label, icon) — keys match the dict built in app.py. Edit labels here.
NAV_ITEMS = [
    ("home", "Home", None),
    ("playground", "AI Playground", None),
    ("evaluation", "Evaluation", ":material/bar_chart:"),
    ("inside_models", "Model Comparison", ":material/balance:"),
]

BRAND_HTML = """
<div class="brand">
  <span class="brand-logo" aria-hidden="true"></span>
  <span class="brand-name">STS LAB</span>
  <span class="brand-divider"></span>
  <span class="brand-tag">Semantic Textual Similarity</span>
</div>
"""


def load_css(*names):
    """Inject assets/css/<name>.css for each name (e.g. 'global', 'home')."""
    css = "\n".join((ASSETS / "css" / f"{n}.css").read_text(encoding="utf-8") for n in names)
    st.markdown(f"<style>{FONTS}\n{css}</style>", unsafe_allow_html=True)


def load_html(name, section=None, **values):
    """Read assets/html/<name>.html. With `section`, return only the block that follows
    `<!-- @section: section -->`. {{placeholders}} are filled from `values`."""
    html = (ASSETS / "html" / f"{name}.html").read_text(encoding="utf-8")
    if section:
        match = re.search(rf"<!-- @section: {section} -->(.*?)(?=<!-- @section:|\Z)", html, re.S)
        if not match:
            raise KeyError(f"Section '{section}' not found in {name}.html")
        html = match.group(1)
    for key, val in values.items():
        html = html.replace("{{" + key + "}}", str(val))
    return html


def page_link(key, label, **kwargs):
    """st.page_link to a page registered in app.py (pages dict stored in session_state)."""
    st.page_link(st.session_state["pages"][key], label=label, **kwargs)


def render_nav(active):
    """Top navigation bar shared by every page. `active` is the current page key."""
    with st.container(key="topnav"):
        st.html(BRAND_HTML)
        with st.container(key="navlinks"):
            for key, label, icon in NAV_ITEMS:
                with st.container(key=f"navitem-{key}{'-active' if key == active else ''}"):
                    page_link(key, label, icon=icon)
        with st.container(key="navcta"):
            page_link("playground", "Try the Playground", icon=":material/play_arrow:")