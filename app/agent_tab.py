import time

import streamlit as st

from diagrams import agent_flow_svg
from src.common.constants import (
    CACHE_NODE,
    FALLBACK_NODE,
    GRADE_FAILURE_RETRY_NODE,
    GRADER_NODE,
    PRODUCER_NODE,
    STOP_REASON_CACHE_HIT,
    STOP_REASON_VERIFIED,
    TOOL_NODE,
    VERIFIER_NODE,
    VERIFY_FAILURE_RETRY_NODE,
)

REPLAY_SECONDS_PER_STEP = 0.6

# The diagram box of each node that writes a history entry
NODE_TO_BOX = {
    CACHE_NODE: "Cache lookup",
    TOOL_NODE: "Tool: MCP retrieve",
    GRADER_NODE: "Grader",
    GRADE_FAILURE_RETRY_NODE: "Grade failure retry",
    PRODUCER_NODE: "Producer",
    VERIFIER_NODE: "Verifier",
    VERIFY_FAILURE_RETRY_NODE: "Verify failure retry",
    FALLBACK_NODE: "Fallback message",
}

# Boxes that pass the flow on without doing work in this app: drawn "off", not replayed
PASS_THROUGH_BOXES = ["Contextualize Question"]


def starting_box_states(use_cache):
    """
    Input: True if the cache toggle is on.
    Output: {box: state} before any step runs; Contextualize Question is always off (no chat history is sent),
    Cache lookup and Cache store are off when the cache is off.
    """
    box_states = {"Contextualize Question": "off"}
    if not use_cache:
        box_states["Cache lookup"] = "off"
        box_states["Cache store"] = "off"
    return box_states


def build_box_sequence(state, use_cache):
    """
    Input: the AgentState after run_loop; True if the cache was on.
    Output: the boxes in the order the run went through them, from Question to the final box.
    """
    box_sequence = ["Question", "Contextualize Question"]
    if not use_cache:
        box_sequence.append("Cache lookup")
    for history_entry in state.history:
        box_sequence.append(NODE_TO_BOX[history_entry.node])
    if state.loop.stop_reason == STOP_REASON_CACHE_HIT:
        box_sequence.append("Cached answer")
    if state.loop.stop_reason == STOP_REASON_VERIFIED:
        box_sequence.append("Verified answer")
        if use_cache:
            box_sequence.append("Cache store")
    return box_sequence


def build_box_notes(state):
    """
    Input: the AgentState after run_loop.
    Output: {box: note} with each node box's time, and its number of runs when it ran more than once.
    """
    seconds_per_box = {}
    runs_per_box = {}
    previous_elapsed_seconds = 0.0
    for history_entry in state.history:
        box_name = NODE_TO_BOX[history_entry.node]
        step_seconds = history_entry.elapsed_seconds - previous_elapsed_seconds
        previous_elapsed_seconds = history_entry.elapsed_seconds
        seconds_per_box[box_name] = seconds_per_box.get(box_name, 0.0) + step_seconds
        runs_per_box[box_name] = runs_per_box.get(box_name, 0) + 1

    box_notes = {"Contextualize Question": "only on follow-ups"}
    for box_name in seconds_per_box:
        note = f"{seconds_per_box[box_name]:.2f} s"
        if runs_per_box[box_name] > 1:
            note = str(runs_per_box[box_name]) + " runs, " + note
        box_notes[box_name] = note
    return box_notes


def draw_flow(placeholder, box_states, box_notes, taken_edges):
    placeholder.markdown(agent_flow_svg(box_states, box_notes, taken_edges), unsafe_allow_html=True)


def replay_flow(placeholder, state, use_cache):
    """
    Input: the diagram placeholder; the AgentState after run_loop; True if the cache was on.
    What it does: lights up the boxes one by one in the order of state.history, then shows each box's time.
    """
    box_sequence = build_box_sequence(state, use_cache)
    box_notes = build_box_notes(state)
    box_states = starting_box_states(use_cache)
    shown_notes = {"Contextualize Question": box_notes["Contextualize Question"]}
    taken_edges = set()
    previous_box = ""
    for box_name in box_sequence:
        if previous_box != "":
            taken_edges.add((previous_box, box_name))
        previous_box = box_name
        if box_states.get(box_name, "idle") == "off":
            continue
        box_states[box_name] = "active"
        draw_flow(placeholder, box_states, shown_notes, taken_edges)
        time.sleep(REPLAY_SECONDS_PER_STEP)
        box_states[box_name] = "done"
        if box_name in box_notes:
            shown_notes[box_name] = box_notes[box_name]
    draw_flow(placeholder, box_states, box_notes, taken_edges)


def draw_finished_flow(placeholder, state, use_cache):
    """
    Input: the diagram placeholder; the AgentState after run_loop; True if the cache was on.
    What it does: draws every box the run went through as done, with its time, without the replay.
    """
    box_sequence = build_box_sequence(state, use_cache)
    box_states = starting_box_states(use_cache)
    taken_edges = set()
    previous_box = ""
    for box_name in box_sequence:
        if previous_box != "":
            taken_edges.add((previous_box, box_name))
        previous_box = box_name
        if box_states.get(box_name, "idle") != "off":
            box_states[box_name] = "done"
    draw_flow(placeholder, box_states, build_box_notes(state), taken_edges)


def draw_answer(state):
    """
    Input: the AgentState after run_loop.
    What it does: inside the answer card, the title and the verified answer, cached answer or fallback message
    in a 150 px scroll area.
    """
    title = "Fallback message"
    if state.loop.stop_reason == STOP_REASON_VERIFIED:
        title = "Answer"
    if state.loop.stop_reason == STOP_REASON_CACHE_HIT:
        title = "Cached answer"
    st.markdown("**" + title + "**")
    # Fixed height with its own scroll bar, so a long answer does not make the page scroll
    with st.container(height=150, border=False):
        st.markdown(state.output)


def draw_cards(state, use_cache):
    """
    Input: the AgentState after run_loop; True if the cache was on.
    What it does: row 1 shows the last grader and verifier scores; row 2 shows retries, cache, cost and time
    (read the same way as build_question_result in main.py).
    """
    grader_relevance_text = "not run"
    if state.grader is not None:
        grader_relevance_text = f"{state.grader.retrieve_eval.relevance_score:.2f}"
    verifier_groundedness_text = "not run"
    verifier_relevance_text = "not run"
    if state.verifier is not None:
        verifier_groundedness_text = f"{state.verifier.answer_eval.groundedness_score:.2f}"
        verifier_relevance_text = f"{state.verifier.answer_eval.relevance_score:.2f}"

    total_cost_usd = 0.0
    total_seconds = 0.0
    for history_entry in state.history:
        total_seconds = history_entry.elapsed_seconds
        if history_entry.usage is not None:
            total_cost_usd = total_cost_usd + history_entry.usage.cost_usd

    cache_text = "Off"
    if use_cache and state.cache is not None:
        cache_text = "Miss"
        if state.cache.is_hit:
            cache_text = "Hit"

    first_row_cards = [
        ("Grader relevance", grader_relevance_text),
        ("Verifier groundedness", verifier_groundedness_text),
        ("Verifier relevance", verifier_relevance_text),
    ]
    first_row_columns = st.columns(3)
    for column, (card_label, card_value) in zip(first_row_columns, first_row_cards):
        with column:
            st.metric(card_label, card_value)

    second_row_cards = [
        ("Grade retries", str(state.loop.grade_failure_retry_count)),
        ("Verify retries", str(state.loop.verify_failure_retry_count)),
        ("Cache", cache_text),
        ("Cost", f"${total_cost_usd:.4f}"),
        ("Time", f"{total_seconds:.2f} s"),
    ]
    second_row_columns = st.columns(5)
    for column, (card_label, card_value) in zip(second_row_columns, second_row_cards):
        with column:
            st.metric(card_label, card_value)


def render_agent_tab(get_backend, questions):
    """
    Input: get_backend, a function that returns the agent backend (built once); questions, the fixed question texts.
    What it does: draws the Agent tab: dataset, question, cache toggle, Ask, the flow, the answer and the cards.
    """
    # Controls in one row across the top
    dataset_column, question_column, cache_column, ask_column = st.columns(
        [1.3, 5.6, 1, 0.6], vertical_alignment="bottom")
    with dataset_column:
        st.markdown("**Dataset:** Jeep Gladiator 2023 owner's manual")
    with question_column:
        question = st.selectbox("Question", questions, key="agent_question")
    with cache_column:
        use_cache = st.toggle("Use cache", value=True, key="agent_use_cache")
    with ask_column:
        is_ask_clicked = st.button("Ask", key="agent_ask", type="primary")

    # Workflow on the left, answer and cards on the right
    flow_column, cards_column = st.columns([3, 2])
    # The diagram sits in a card, so both columns start with a card border (as on the Overview)
    with flow_column:
        with st.container(border=True, key="agent_diagram_card"):
            flow_placeholder = st.empty()

    if is_ask_clicked:
        box_states = starting_box_states(use_cache)
        draw_flow(flow_placeholder, box_states, {"Contextualize Question": "only on follow-ups"}, set())
        with st.spinner("Running the agent loop..."):
            state = get_backend().ask(question, use_cache)
        st.session_state["agent_result"] = {"state": state, "use_cache": use_cache}
        replay_flow(flow_placeholder, state, use_cache)
    elif "agent_result" in st.session_state:
        result = st.session_state["agent_result"]
        draw_finished_flow(flow_placeholder, result["state"], result["use_cache"])
    else:
        box_states = starting_box_states(use_cache)
        draw_flow(flow_placeholder, box_states, {"Contextualize Question": "only on follow-ups"}, set())

    if "agent_result" in st.session_state:
        result = st.session_state["agent_result"]
        # One card: the answer, then the stats inside the same card (as on the Overview)
        with cards_column:
            with st.container(border=True, key="agent_answer_card"):
                draw_answer(result["state"])
                draw_cards(result["state"], result["use_cache"])
