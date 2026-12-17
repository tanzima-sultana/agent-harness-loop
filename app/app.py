# Local demo app. Run from the repo root:
#   ALLOW_PAID_API=1 streamlit run app/app.py
# It opens at a localhost address that only this computer can reach.

import json
import os
import sys

import yaml

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
AGENT_ROOT = os.path.dirname(APP_FOLDER)
if AGENT_ROOT not in sys.path:
    sys.path.insert(0, AGENT_ROOT)

import streamlit as st

from agent_tab import render_agent_tab
from overview_tab import render_overview_tab
from rag_tab import render_rag_tab

st.set_page_config(page_title="RAG and Agent Loop", layout="wide")
# Less empty space above and below the page, Streamlit's header bar hidden (it covered the title),
# a soft fill for the answer cards (Streamlit has no fill option for containers),
# smaller numbers on every stat, and the question dropdowns in the same soft colors as the flow boxes
st.markdown(
    "<style>"
    ".block-container, [data-testid=\"stMainBlockContainer\"] {padding-top: 1rem; padding-bottom: 1rem;}"
    "header[data-testid=\"stHeader\"] {display: none;}"
    ".st-key-answer_card, .st-key-agent_answer_card, .st-key-overview_rag_card, .st-key-overview_agent_card, "
    ".st-key-overview_diagram_card, .st-key-rag_diagram_card, .st-key-agent_diagram_card {background-color: #f8fafc;}"
    "[data-testid=\"stMetricValue\"] {font-size: 0.95rem;}"
    ".st-key-rag_question div[data-baseweb=\"select\"] > div, "
    ".st-key-agent_question div[data-baseweb=\"select\"] > div, "
    ".st-key-overview_question div[data-baseweb=\"select\"] > div "
    "{background-color: #eef2ff; border-color: #a5b4fc; color: #4338ca;}"
    "</style>",
    unsafe_allow_html=True,
)


@st.cache_data
def load_app_config():
    with open(os.path.join(APP_FOLDER, "app_config.yaml"), "r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


@st.cache_data
def load_questions(questions_file):
    with open(os.path.join(AGENT_ROOT, questions_file), "r", encoding="utf-8") as file:
        content = json.load(file)
    return [question["question"] for question in content["questions"]]


@st.cache_resource(show_spinner="Loading the RAG pipeline...")
def get_rag_backend():
    from rag_backend import RagBackend
    app_config = load_app_config()
    return RagBackend(st.secrets["rag_eval_root"], app_config["rag_ask_config"])


@st.cache_resource(show_spinner="Loading the agent config...")
def get_agent_backend():
    from agent_backend import AgentBackend
    return AgentBackend()


app_config = load_app_config()
questions = load_questions(app_config["questions_file"])

st.markdown("#### RAG and Agent Loop")
overview_tab, rag_tab, agent_tab = st.tabs(["Overview", "RAG", "Agent"])
with overview_tab:
    render_overview_tab(get_rag_backend, get_agent_backend, questions)
with rag_tab:
    render_rag_tab(get_rag_backend, questions)
with agent_tab:
    render_agent_tab(get_agent_backend, questions)
