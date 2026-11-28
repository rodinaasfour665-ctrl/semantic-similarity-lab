import streamlit as st

from ui import load_css, load_html, page_link

ARROW = ":material/arrow_right_alt:"


def _html(section):
    return st.html(load_html("home", section))


def render():
    load_css("home")

    # Hero: copy + CTAs on the left, illustrative card on the right
    with st.container(key="home-hero"):
        with st.container(key="hero-copy"):
            _html("hero_text")
            with st.container(key="hero-actions"):
                with st.container(key="cta-primary"):
                    page_link("playground", "Start Comparing", icon=ARROW, icon_position="right")
                with st.container(key="cta-secondary"):
                    page_link("inside_models", "Explore the Models")
        _html("hero_mock")

    with st.container(key="home-how"):
        _html("how_it_works")

    with st.container(key="home-models"):
        _html("models_head")
        with st.container(key="model-cards"):
            with st.container(key="model-scratch"):
                _html("model_scratch")
                page_link("inside_models", "Learn more", icon=ARROW, icon_position="right")
            with st.container(key="model-distilbert"):
                _html("model_distilbert")
                page_link("inside_models", "Learn more", icon=ARROW, icon_position="right")