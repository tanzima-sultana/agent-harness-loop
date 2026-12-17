import time

import streamlit as st

from diagrams import ANSWER_EVAL_STEP, RAG_ANSWER_STEPS, rag_flow_svg

REPLAY_SECONDS_PER_STEP = 0.6


def step_seconds(response):
    """
    Input: RAG-Eval's Response.
    Output: {answering step: seconds} from its latency and the answer eval latency.
    """
    return {
        "Query": response.latency.query_seconds,
        "Retrieval": response.latency.retrieval_seconds,
        "Context": response.latency.context_seconds,
        "Prompt": response.latency.prompt_seconds,
        "Answer": response.latency.answer_seconds,
        ANSWER_EVAL_STEP: response.answer_eval_latency,
    }


def starting_states_and_notes(run_answer_eval):
    """
    Input: True if the answer eval toggle is on.
    Output: the states and notes of a flow with no step run yet; the answer eval step is "off" when its toggle is off.
    """
    states = {}
    notes = {}
    if not run_answer_eval:
        states[ANSWER_EVAL_STEP] = "off"
        notes[ANSWER_EVAL_STEP] = "off"
    return states, notes


def draw_flow(placeholder, states, notes):
    placeholder.markdown(rag_flow_svg(states, notes), unsafe_allow_html=True)


def replay_flow(placeholder, response, run_answer_eval):
    """
    Input: the diagram placeholder; the Response; True if the answer eval ran.
    What it does: lights up the answering steps one by one, each with its time. The answer eval step only when it ran.
    """
    seconds = step_seconds(response)
    states, notes = starting_states_and_notes(run_answer_eval)
    for step in RAG_ANSWER_STEPS:
        if step == ANSWER_EVAL_STEP and not run_answer_eval:
            continue
        states[step] = "active"
        draw_flow(placeholder, states, notes)
        time.sleep(REPLAY_SECONDS_PER_STEP)
        states[step] = "done"
        notes[step] = f"{seconds[step]:.2f} s"
    draw_flow(placeholder, states, notes)


def draw_finished_flow(placeholder, response, run_answer_eval):
    """
    Input: the diagram placeholder; the Response; True if the answer eval ran.
    What it does: draws every step that ran as done, with its time, without the replay.
    """
    seconds = step_seconds(response)
    states, notes = starting_states_and_notes(run_answer_eval)
    for step in RAG_ANSWER_STEPS:
        if step == ANSWER_EVAL_STEP and not run_answer_eval:
            continue
        states[step] = "done"
        notes[step] = f"{seconds[step]:.2f} s"
    draw_flow(placeholder, states, notes)


def draw_answer(response):
    """
    Input: the Response.
    What it does: inside the answer card, the title and the answer with citations in a 150 px scroll area.
    """
    st.markdown("**Answer**")
    if response.status.state != "successful":
        st.error(response.status.message)
        st.caption(response.status.dev_msg)
        return
    # Fixed height with its own scroll bar, so a long answer does not make the page scroll
    with st.container(height=150, border=False):
        st.markdown(response.answer.answer_texts)
        if len(response.citations) > 0:
            st.markdown("**Citations**")
            for citation in response.citations:
                pages = ", ".join(str(page) for page in citation.page_numbers)
                st.caption(f"[{citation.number}] {citation.source}, pages {pages}")


def draw_eval_cards(response, run_answer_eval):
    """
    Input: the Response; True if the answer eval ran.
    What it does: row 1 shows faithfulness, relevance and the judge LLM; row 2 shows the judge's cost, latency,
    tokens and cache hit. Shows only a note when the answer eval is off.
    """
    if not run_answer_eval:
        st.caption("Answer eval is off.")
        return
    scores = response.answer_eval.scores
    judge_model = response.answer_eval_model

    # Row 1: the scores and the judge LLM
    first_row_columns = st.columns(3)
    for column, (metric_key, metric_label) in zip(first_row_columns[:2], [("faithfulness", "Faithfulness"),
                                                                          ("relevance", "Relevance")]):
        with column:
            if metric_key in scores:
                st.metric(metric_label, f"{scores[metric_key]:.2f}")
            else:
                st.metric(metric_label, "not available")
    with first_row_columns[2]:
        st.metric("Judge LLM", judge_model.llm_model)

    # Row 2: the judge call's cost, latency, tokens and cache hit
    cache_hit_text = "No"
    if judge_model.cache_hit:
        cache_hit_text = "Yes"
    second_row_cards = [
        ("Cost", f"${judge_model.cost_usd:.4f}"),
        ("Latency", f"{response.answer_eval_latency:.2f} s"),
        ("Tokens in / out", f"{judge_model.input_tokens} / {judge_model.output_tokens}"),
        ("Cache hit", cache_hit_text),
    ]
    second_row_columns = st.columns(4)
    for column, (card_label, card_value) in zip(second_row_columns, second_row_cards):
        with column:
            st.metric(card_label, card_value)


def render_rag_tab(get_backend, questions):
    """
    Input: get_backend, a function that returns the RAG backend (built once); questions, the fixed question texts.
    What it does: draws the RAG tab: question, cache toggle, answer eval toggle, Ask, the flow, the answer and the eval cards.
    """
    # Controls in one row across the top
    dataset_column, question_column, cache_column, eval_column, ask_column = st.columns(
        [1.3, 4, 1, 1.6, 0.6], vertical_alignment="bottom")
    with dataset_column:
        st.markdown("**Dataset:** Jeep Gladiator 2023 owner's manual")
    with question_column:
        question = st.selectbox("Question", questions, key="rag_question")
    with cache_column:
        use_cache = st.toggle("Use cache", value=True, key="rag_use_cache")
    with eval_column:
        run_answer_eval = st.toggle("Answer eval (paid judge call)", value=False, key="rag_answer_eval")
    with ask_column:
        is_ask_clicked = st.button("Ask", key="rag_ask", type="primary")

    # Workflow on the left, answer and cards on the right
    flow_column, cards_column = st.columns([3, 2])
    # The diagram sits in a card, so both columns start with a card border (as on the Overview)
    with flow_column:
        with st.container(border=True, key="rag_diagram_card"):
            flow_placeholder = st.empty()

    if is_ask_clicked:
        starting_states, starting_notes = starting_states_and_notes(run_answer_eval)
        draw_flow(flow_placeholder, starting_states, starting_notes)
        with st.spinner("Answering..."):
            response = get_backend().ask(question, run_answer_eval, use_cache)
        st.session_state["rag_result"] = {"response": response, "run_answer_eval": run_answer_eval}
        if response.status.state == "successful":
            replay_flow(flow_placeholder, response, run_answer_eval)
        else:
            draw_flow(flow_placeholder, starting_states, starting_notes)
    elif "rag_result" in st.session_state:
        result = st.session_state["rag_result"]
        draw_finished_flow(flow_placeholder, result["response"], result["run_answer_eval"])
    else:
        starting_states, starting_notes = starting_states_and_notes(run_answer_eval)
        draw_flow(flow_placeholder, starting_states, starting_notes)

    if "rag_result" in st.session_state:
        result = st.session_state["rag_result"]
        # One card: the answer, then the eval stats inside the same card (as on the Overview)
        with cards_column:
            with st.container(border=True, key="answer_card"):
                draw_answer(result["response"])
                draw_eval_cards(result["response"], result["run_answer_eval"])
