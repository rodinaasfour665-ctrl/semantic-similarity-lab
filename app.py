import streamlit as st

from pages import evaluation, home, inside_models, playground
from ui import load_css, render_nav

st.set_page_config(page_title="Semantic Similarity Lab", page_icon="🔎", layout="wide")
load_css("global")

pages = {
    "home": st.Page(home.render, title="Home", url_path="home", default=True),
    "playground": st.Page(playground.render, title="AI Playground", url_path="playground"),
    "evaluation": st.Page(evaluation.render, title="Evaluation", url_path="evaluation"),
    "inside_models": st.Page(inside_models.render, title="Inside the Models", url_path="inside-models"),
}
st.session_state["pages"] = pages  # lets ui.page_link() link to any page

current = st.navigation(list(pages.values()), position="hidden")  # custom nav is drawn by render_nav
render_nav(next(k for k, p in pages.items() if p.url_path == current.url_path))
current.run()