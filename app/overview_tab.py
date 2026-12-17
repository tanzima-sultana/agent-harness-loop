import os
import time

import streamlit as st

from make_overview_gif import EDGES, draw_frame, load_fonts
from src.common.constants import (
    CACHE_NODE,
    FALLBACK_NODE,
    GRADE_FAILURE_RETRY_NODE,
    GRADER_NODE,
    PRODUCER_NODE,
    STOP_REASON_CACHE_HIT,
    STOP_REASON_MAX_GRADE_FAILURE_RETRIES,
    STOP_REASON_MAX_VERIFY_FAILURE_RETRIES,
    STOP_REASON_VERIFIED,
    TOOL_NODE,
    VERIFIER_NODE,
    VERIFY_FAILURE_RETRY_NODE,
)

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
OVERVIEW_GIF_PATH = os.path.join(APP_FOLDER, "gif", "overview.gif")

REPLAY_SECONDS_PER_STEP = 0.6
PAUSE_SECONDS_BETWEEN_PARTS = 1.5

RAG_BUILD_BOXES = ["Ingestion", "Chunking", "Embedding", "Indexing"]
RAG_ANSWER_BOXES = ["Query", "Retrieval", "Context", "Prompt", "Answer", "Answer eval"]

# The overview box of each agent node that writes a history entry
NODE_TO_BOX = {
    CACHE_NODE: "Cache lookup",
    TOOL_NODE: "Tool",
    GRADER_NODE: "Grader",
    GRADE_FAILURE_RETRY_NODE: "Grade failure retry",
    PRODUCER_NODE: "Producer",
    VERIFIER_NODE: "Verifier",
    VERIFY_FAILURE_RETRY_NODE: "Verify failure retry",
    FALLBACK_NODE: "Fallback message",
}


@st.cache_resource
def get_fonts():
    """
    Input: none.
    Output: the overview drawing fonts, loaded once.
    """
    return load_fonts()


def edge_keys():
    """
    Input: none.
    Output: the set of (from box, to box) of every overview edge.
    """
    keys = set()
    for from_box, to_box, points, label, label_position in EDGES:
        keys.add((from_box, to_box))
    return keys


def show_frame(placeholder, box_states, lit_edges, caption, box_notes):
    """
    Input: the diagram placeholder; {box: state}; lit edges; caption; {box: note}.
    What it does: draws one overview frame and shows it at the full width of its column.
    """
    frame = draw_frame(get_fonts(), box_states, lit_edges, caption, box_notes)
    placeholder.image(frame, width="stretch")


def replay_steps(placeholder, box_sequence, box_states, box_notes, final_notes, caption, extra_edges, lit_edges):
    """
    Input: the placeholder; the boxes in the order they light; the starting states and notes; the notes shown once
    a box is done; the caption; {box: edges that also light with it}; the edges lit from the start.
    Output: the final states and lit edges. Boxes in the "off" state are passed through without lighting.
    """
    all_edges = edge_keys()
    previous_box = ""
    for box_name in box_sequence:
        if (previous_box, box_name) in all_edges:
            lit_edges.add((previous_box, box_name))
        for extra_edge in extra_edges.get(box_name, []):
            lit_edges.add(extra_edge)
        previous_box = box_name
        if box_states.get(box_name, "idle") == "off":
            continue
        box_states[box_name] = "active"
        show_frame(placeholder, box_states, lit_edges, caption, box_notes)
        time.sleep(REPLAY_SECONDS_PER_STEP)
        box_states[box_name] = "done"
        if box_name in final_notes:
            box_notes[box_name] = final_notes[box_name]
    show_frame(placeholder, box_states, lit_edges, caption, box_notes)
    return box_states, lit_edges


def rag_replay_inputs(response, run_answer_eval):
    """
    Input: RAG-Eval's Response; True if the answer eval ran.
    Output: the RAG part's box order, starting states, notes (times) and caption.
    """
    seconds = {
        "Query": response.latency.query_seconds,
        "Retrieval": response.latency.retrieval_seconds,
        "Context": response.latency.context_seconds,
        "Prompt": response.latency.prompt_seconds,
        "Answer": response.latency.answer_seconds,
        "Answer eval": response.answer_eval_latency,
    }
    box_states = {"Contextualize Question": "off"}
    for box_name in RAG_BUILD_BOXES:
        box_states[box_name] = "done"
    final_notes = {}
    for box_name in RAG_ANSWER_BOXES:
        final_notes[box_name] = f"{seconds[box_name]:.2f} s"
    caption = "RAG path"
    if run_answer_eval:
        caption = "RAG path, with answer eval"
    else:
        box_states["Answer eval"] = "off"
        final_notes["Answer eval"] = "off"
    return RAG_ANSWER_BOXES, box_states, final_notes, caption


def agent_replay_inputs(state, use_cache):
    """
    Input: the AgentState after run_loop; True if the cache was on.
    Output: the agent part's box order, starting states, notes (times, runs) and caption built from the run.
    Each Tool call also lights RAG Retrieval through the MCP arrows.
    """
    box_states = {"Contextualize Question": "off"}
    if not use_cache:
        box_states["Cache lookup"] = "off"
        box_states["Cache store"] = "off"

    box_sequence = ["Question", "Contextualize Question"]
    if not use_cache:
        box_sequence.append("Cache lookup")
    for history_entry in state.history:
        box_name = NODE_TO_BOX[history_entry.node]
        box_sequence.append(box_name)
        if box_name == "Tool":
            box_sequence.append("Retrieval")
            box_sequence.append("Tool")
    if state.loop.stop_reason == STOP_REASON_CACHE_HIT:
        box_sequence.append("Cached answer")
    if state.loop.stop_reason == STOP_REASON_VERIFIED:
        box_sequence.append("Verified answer")
        if use_cache:
            box_sequence.append("Cache store")

    # Time of each node box, and its number of runs when more than one
    seconds_per_box = {}
    runs_per_box = {}
    previous_elapsed_seconds = 0.0
    for history_entry in state.history:
        box_name = NODE_TO_BOX[history_entry.node]
        step_seconds = history_entry.elapsed_seconds - previous_elapsed_seconds
        previous_elapsed_seconds = history_entry.elapsed_seconds
        seconds_per_box[box_name] = seconds_per_box.get(box_name, 0.0) + step_seconds
        runs_per_box[box_name] = runs_per_box.get(box_name, 0) + 1
    final_notes = {}
    for box_name in seconds_per_box:
        note = f"{seconds_per_box[box_name]:.2f} s"
        if runs_per_box[box_name] > 1:
            note = str(runs_per_box[box_name]) + "x " + note
        final_notes[box_name] = note

    # Caption from the run, in the style of the GIF's captions
    caption_parts = []
    if state.loop.stop_reason == STOP_REASON_CACHE_HIT:
        caption_parts.append("cache hit")
    else:
        if use_cache:
            caption_parts.append("cache miss")
        else:
            caption_parts.append("cache off")
        if state.loop.grade_failure_retry_count > 0:
            caption_parts.append("query rewritten " + str(state.loop.grade_failure_retry_count) + "x")
        if state.loop.stop_reason == STOP_REASON_MAX_GRADE_FAILURE_RETRIES:
            caption_parts.append("grader fail, no retries left, fallback")
        else:
            caption_parts.append("grader pass")
            if state.loop.verify_failure_retry_count > 0:
                caption_parts.append("system prompt revised " + str(state.loop.verify_failure_retry_count) + "x")
            if state.loop.stop_reason == STOP_REASON_MAX_VERIFY_FAILURE_RETRIES:
                caption_parts.append("verifier fail, no retries left, fallback")
            if state.loop.stop_reason == STOP_REASON_VERIFIED:
                caption_parts.append("verifier pass")
    caption = "Agent: " + ", ".join(caption_parts)
    return box_sequence, box_states, final_notes, caption


def replay_both(placeholder, response, run_answer_eval, state, use_cache):
    """
    Input: the placeholder; the RAG Response and its eval toggle; the AgentState and its cache toggle.
    What it does: replays the RAG part, pauses, then replays the agent part on the overview diagram.
    """
    if response.status.state == "successful":
        box_sequence, box_states, final_notes, caption = rag_replay_inputs(response, run_answer_eval)
        box_notes = {}
        if not run_answer_eval:
            box_notes["Answer eval"] = "off"
        extra_edges = {"Retrieval": [("Indexing", "Retrieval")]}
        build_edges = {("Ingestion", "Chunking"), ("Chunking", "Embedding"), ("Embedding", "Indexing")}
        replay_steps(placeholder, box_sequence, box_states, box_notes, final_notes, caption, extra_edges, build_edges)
        time.sleep(PAUSE_SECONDS_BETWEEN_PARTS)

    draw_final_agent_frame(placeholder, state, use_cache, replay=True)


def draw_final_agent_frame(placeholder, state, use_cache, replay=False):
    """
    Input: the placeholder; the AgentState; True if the cache was on; True to light the steps one by one.
    What it does: draws the agent part, replayed or at once (after a rerun of the page).
    """
    box_sequence, box_states, final_notes, caption = agent_replay_inputs(state, use_cache)
    if replay:
        replay_steps(placeholder, box_sequence, box_states, {}, final_notes, caption, {}, set())
        return
    all_edges = edge_keys()
    lit_edges = set()
    previous_box = ""
    for box_name in box_sequence:
        if (previous_box, box_name) in all_edges:
            lit_edges.add((previous_box, box_name))
        previous_box = box_name
        if box_states.get(box_name, "idle") != "off":
            box_states[box_name] = "done"
    show_frame(placeholder, box_states, lit_edges, caption, final_notes)


def draw_rag_card(response, run_answer_eval):
    """
    Input: the RAG Response; True if the answer eval ran.
    What it does: the RAG card: answer with citations, eval scores (when on), cost and time.
    """
    with st.container(border=True, key="overview_rag_card"):
        st.markdown("**RAG**")
        if response.status.state != "successful":
            st.error(response.status.message)
            st.caption(response.status.dev_msg)
            return
        # Fixed height with its own scroll bar, so a long answer does not make the page scroll
        with st.container(height=150, border=False):
            st.markdown(response.answer.answer_texts)
            for citation in response.citations:
                pages = ", ".join(str(page) for page in citation.page_numbers)
                st.caption(f"[{citation.number}] {citation.source}, pages {pages}")

        total_cost_usd = response.cost_usd
        total_seconds = response.latency.total_seconds
        cards = []
        if run_answer_eval:
            total_cost_usd = total_cost_usd + response.answer_eval_model.cost_usd
            total_seconds = total_seconds + response.answer_eval_latency
            scores = response.answer_eval.scores
            for metric_key, metric_label in [("faithfulness", "Faithfulness"), ("relevance", "Relevance")]:
                if metric_key in scores:
                    cards.append((metric_label, f"{scores[metric_key]:.2f}"))
                else:
                    cards.append((metric_label, "not available"))
        cards.append(("Cost", f"${total_cost_usd:.4f}"))
        cards.append(("Time", f"{total_seconds:.2f} s"))
        columns = st.columns(len(cards))
        for column, (card_label, card_value) in zip(columns, cards):
            with column:
                st.metric(card_label, card_value)


def draw_agent_card(state, use_cache):
    """
    Input: the AgentState; True if the cache was on.
    What it does: the Agent card: answer, cached answer or fallback message; scores, retries, cache, cost and time.
    """
    title = "Agent: fallback message"
    if state.loop.stop_reason == STOP_REASON_VERIFIED:
        title = "Agent: verified answer"
    if state.loop.stop_reason == STOP_REASON_CACHE_HIT:
        title = "Agent: cached answer"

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
    retries_text = str(state.loop.grade_failure_retry_count) + " / " + str(state.loop.verify_failure_retry_count)

    with st.container(border=True, key="overview_agent_card"):
        st.markdown("**" + title + "**")
        # Fixed height with its own scroll bar, so a long answer does not make the page scroll
        with st.container(height=150, border=False):
            st.markdown(state.output)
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
            ("Retries (grade / verify)", retries_text),
            ("Cache", cache_text),
            ("Cost", f"${total_cost_usd:.4f}"),
            ("Time", f"{total_seconds:.2f} s"),
        ]
        second_row_columns = st.columns(4)
        for column, (card_label, card_value) in zip(second_row_columns, second_row_cards):
            with column:
                st.metric(card_label, card_value)


def render_overview_tab(get_rag_backend, get_agent_backend, questions):
    """
    Input: functions that return the RAG and agent backends (built once); the fixed question texts.
    What it does: one question through both. Before Ask it shows the scripted GIF; on Ask it runs the RAG, then the
    agent, replays both on the overview diagram, and shows the RAG and Agent cards side by side.
    """
    # Controls in one row across the top
    dataset_column, question_column, cache_column, eval_column, ask_column = st.columns(
        [1.3, 4, 1, 1.6, 0.6], vertical_alignment="bottom")
    with dataset_column:
        st.markdown("**Dataset:** Jeep Gladiator 2023 owner's manual")
    with question_column:
        question = st.selectbox("Question", questions, key="overview_question")
    with cache_column:
        use_cache = st.toggle("Use cache", value=True, key="overview_use_cache")
    with eval_column:
        run_answer_eval = st.toggle("Answer eval (paid judge call)", value=False, key="overview_answer_eval")
    with ask_column:
        is_ask_clicked = st.button("Ask", key="overview_ask", type="primary")

    # Workflow on the left (narrower, so the square diagram fits the screen height), cards on the right
    diagram_column, cards_column = st.columns([9, 11])
    # The diagram sits in a card like the ones on the right, so both columns start with a card border
    with diagram_column:
        with st.container(border=True, key="overview_diagram_card"):
            diagram_placeholder = st.empty()

    if is_ask_clicked:
        diagram_placeholder.image(OVERVIEW_GIF_PATH, width="stretch")
        with st.spinner("Running the RAG..."):
            response = get_rag_backend().ask(question, run_answer_eval, use_cache)
        with st.spinner("Running the agent loop..."):
            state = get_agent_backend().ask(question, use_cache)
        st.session_state["overview_result"] = {
            "response": response,
            "run_answer_eval": run_answer_eval,
            "state": state,
            "use_cache": use_cache,
        }
        replay_both(diagram_placeholder, response, run_answer_eval, state, use_cache)
    elif "overview_result" in st.session_state:
        result = st.session_state["overview_result"]
        draw_final_agent_frame(diagram_placeholder, result["state"], result["use_cache"])
    else:
        diagram_placeholder.image(OVERVIEW_GIF_PATH, width="stretch")

    # Right column: the RAG card on top, the Agent card below, then the two short lines
    with cards_column:
        if "overview_result" in st.session_state:
            result = st.session_state["overview_result"]
            draw_rag_card(result["response"], result["run_answer_eval"])
            draw_agent_card(result["state"], result["use_cache"])
        st.markdown("- **RAG (RAG-Eval):** builds the index in advance, then answers a question from retrieved "
                    "passages, with an optional answer eval.")
        st.markdown("- **Agent Loop (agent-harness-loop):** checks the retrieved passages and its own answer, "
                    "retries when a check fails, and returns a fixed fallback message instead of an unverified answer.")
