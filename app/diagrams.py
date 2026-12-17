# SVG flow diagrams for the demo app, in the colors of the workflow GIF

FONT = "Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"

RAG_COLORS = {"fill": "#eef2ff", "stroke": "#a5b4fc", "text": "#4338ca", "active_fill": "#c7d2fe"}
EDGE_IDLE = "#cbd5e1"
EDGE_DONE = "#64748b"

RAG_BUILD_STEPS = ["Ingestion", "Chunking", "Embedding", "Indexing"]
RAG_ANSWER_STEPS = ["Query", "Retrieval", "Context", "Prompt", "Answer", "Answer eval"]
ANSWER_EVAL_STEP = "Answer eval"

# Grey dashed look of an optional step that is turned off
OFF_COLORS = {"fill": "#f1f5f9", "stroke": "#cbd5e1", "text": "#94a3b8"}


def box(x, y, width, height, label, state, colors, note=""):
    """
    Input: position and size; the label; state "idle", "active", "done" or "off"; the colors; an optional note under the box.
    Output: the SVG of one box.
    """
    fill = colors["fill"]
    stroke = colors["stroke"]
    text_color = colors["text"]
    stroke_width = 1.5
    dash = ""
    glow = ""
    if state == "off":
        fill = OFF_COLORS["fill"]
        stroke = OFF_COLORS["stroke"]
        text_color = OFF_COLORS["text"]
        dash = ' stroke-dasharray="5 4"'
    if state == "done":
        stroke_width = 2
    if state == "active":
        fill = colors["active_fill"]
        stroke_width = 2
        glow = (f'<rect x="{x - 5}" y="{y - 5}" width="{width + 10}" height="{height + 10}" rx="14" '
                f'fill="{colors["stroke"]}" fill-opacity="0.25"/>')
    svg = glow
    svg += (f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="10" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width}"{dash}/>')
    # A label with "\n" is drawn on two lines, 15 px apart, centered in the box
    label_lines = label.split("\n")
    first_line_y = y + height / 2 + 5 - (len(label_lines) - 1) * 7.5
    for line_index, label_line in enumerate(label_lines):
        line_y = first_line_y + line_index * 15
        svg += (f'<text x="{x + width / 2}" y="{line_y}" text-anchor="middle" font-size="13" '
                f'font-weight="700" fill="{text_color}">{label_line}</text>')
    if note != "":
        svg += (f'<text x="{x + width / 2}" y="{y + height + 18}" text-anchor="middle" font-size="12" '
                f'fill="#475569">{note}</text>')
    return svg


def arrow(points, is_done, is_dashed=False):
    """
    Input: the points of the line; True to draw it as passed; True to draw it dashed (into a step that is off).
    Output: the SVG of one arrow with its head at the last point.
    """
    color = EDGE_DONE if is_done else EDGE_IDLE
    width = 2.4 if is_done else 1.6
    dash = ""
    if is_dashed:
        dash = ' stroke-dasharray="5 4"'
    path = " ".join(f"{x},{y}" for x, y in points)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    if x1 > x0:
        head = f"{x1},{y1} {x1 - 10},{y1 - 5} {x1 - 10},{y1 + 5}"
    elif x1 < x0:
        head = f"{x1},{y1} {x1 + 10},{y1 - 5} {x1 + 10},{y1 + 5}"
    else:
        head = f"{x1},{y1} {x1 - 5},{y1 - 10} {x1 + 5},{y1 - 10}"
    return (f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>'
            f'<polygon points="{head}" fill="{color}"/>')


def rag_flow_svg(answer_step_states, answer_step_notes):
    """
    Input: answer_step_states, {step: "idle" | "active" | "done" | "off"} for the answering steps;
    answer_step_notes, {step: text under the box}, such as its time.
    Output: the SVG of the RAG flow. The build steps are drawn as done, since they are built in advance.
    """
    width, height = 1050, 210
    box_width, box_height = 140, 40
    columns = [30, 200, 370, 540, 710, 880]
    build_y, answer_y = 44, 128

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
           f'style="display:block;margin:0 auto;max-width:100%" font-family="{FONT}">')
    # Thin frame with square corners around all steps, drawn first so it sits behind them
    svg += '<rect x="10" y="10" width="1030" height="190" fill="none" stroke="#cbd5e1" stroke-width="1"/>'
    svg += f'<text x="30" y="34" font-size="13" font-weight="700" fill="{RAG_COLORS["text"]}">Built in advance</text>'
    svg += f'<text x="30" y="118" font-size="13" font-weight="700" fill="{RAG_COLORS["text"]}">Answering (live)</text>'

    # Build row: always done
    for index, step in enumerate(RAG_BUILD_STEPS):
        svg += box(columns[index], build_y, box_width, box_height, step, "done", RAG_COLORS)
    for index in range(len(RAG_BUILD_STEPS) - 1):
        start_x = columns[index] + box_width
        svg += arrow([(start_x, build_y + 20), (columns[index + 1], build_y + 20)], True)

    # Indexing -> Retrieval (Retrieval is the second box of the answer row; Query does not read the index)
    retrieval_state = answer_step_states.get("Retrieval", "idle")
    # It comes down near Retrieval's right side
    drop_x = columns[1] + box_width - 20
    svg += arrow([(columns[3] + box_width / 2, build_y + box_height), (columns[3] + box_width / 2, 100),
                  (drop_x, 100), (drop_x, answer_y)],
                 retrieval_state != "idle")

    # Answer row
    for index, step in enumerate(RAG_ANSWER_STEPS):
        svg += box(columns[index], answer_y, box_width, box_height, step,
                   answer_step_states.get(step, "idle"), RAG_COLORS, answer_step_notes.get(step, ""))
    for index in range(len(RAG_ANSWER_STEPS) - 1):
        next_state = answer_step_states.get(RAG_ANSWER_STEPS[index + 1], "idle")
        start_x = columns[index] + box_width
        is_next_off = next_state == "off"
        is_next_reached = next_state != "idle" and not is_next_off
        svg += arrow([(start_x, answer_y + 20), (columns[index + 1], answer_y + 20)], is_next_reached, is_next_off)

    svg += "</svg>"
    return svg


# ---------------------------------------------------------------
# Agent flow
# ---------------------------------------------------------------

# Box names used for states, notes and edges; the label drawn in each box ("\n" = two lines)
AGENT_LABELS = {
    "Question": "Question",
    "Contextualize Question": "Contextualize\nQuestion",
    "Cache lookup": "Cache lookup",
    "Cached answer": "Cached answer",
    "Tool: MCP retrieve": "Tool:\nMCP retrieve",
    "Grader": "Grader",
    "Grade failure retry": "Grade failure\nretry",
    "Producer": "Producer",
    "Verifier": "Verifier",
    "Verify failure retry": "Verify failure\nretry",
    "Fallback message": "Fallback\nmessage",
    "Verified answer": "Verified answer",
    "Cache store": "Cache store",
}

# Top-left corner of each box: columns 30, 200, 370, 540, 710, 880; rows 40, 150, 260, 350
AGENT_POSITIONS = {
    "Question": (30, 40),
    "Contextualize Question": (200, 40),
    "Cache lookup": (370, 40),
    "Cached answer": (540, 40),
    "Tool: MCP retrieve": (200, 150),
    "Grader": (370, 150),
    "Producer": (540, 150),
    "Verifier": (710, 150),
    "Verified answer": (880, 150),
    "Grade failure retry": (370, 260),
    "Verify failure retry": (710, 260),
    "Cache store": (880, 260),
    "Fallback message": (540, 350),
}

# Every edge: (from box, to box, the points of its line, its label)
AGENT_EDGES = [
    ("Question", "Contextualize Question", [(170, 60), (200, 60)], ""),
    ("Contextualize Question", "Cache lookup", [(340, 60), (370, 60)], ""),
    ("Cache lookup", "Cached answer", [(510, 60), (540, 60)], "hit"),
    ("Cache lookup", "Tool: MCP retrieve", [(440, 80), (440, 115), (270, 115), (270, 150)], "miss"),
    ("Tool: MCP retrieve", "Grader", [(340, 170), (370, 170)], ""),
    ("Grader", "Producer", [(510, 170), (540, 170)], "pass"),
    ("Producer", "Verifier", [(680, 170), (710, 170)], ""),
    ("Verifier", "Verified answer", [(850, 170), (880, 170)], "pass"),
    ("Grader", "Grade failure retry", [(440, 190), (440, 260)], "fail"),
    ("Grade failure retry", "Tool: MCP retrieve", [(370, 280), (270, 280), (270, 190)], ""),
    ("Verifier", "Verify failure retry", [(780, 190), (780, 260)], "fail"),
    ("Verify failure retry", "Producer", [(710, 280), (610, 280), (610, 190)], ""),
    ("Verified answer", "Cache store", [(950, 190), (950, 260)], ""),
    ("Grader", "Fallback message", [(510, 185), (525, 185), (525, 370), (540, 370)], "no retries left"),
    ("Verifier", "Fallback message", [(710, 185), (695, 185), (695, 370), (680, 370)], "no retries left"),
]

# Where each edge label is written: the text's start point
AGENT_EDGE_LABEL_POSITIONS = {
    ("Cache lookup", "Cached answer"): (514, 53),
    ("Cache lookup", "Tool: MCP retrieve"): (448, 110),
    ("Grader", "Producer"): (512, 163),
    ("Verifier", "Verified answer"): (852, 163),
    ("Grader", "Grade failure retry"): (448, 232),
    ("Verifier", "Verify failure retry"): (788, 232),
    ("Grader", "Fallback message"): (440, 345),
    ("Verifier", "Fallback message"): (700, 345),
}


def agent_flow_svg(box_states, box_notes, taken_edges):
    """
    Input: box_states, {box: "idle" | "active" | "done" | "off"}; box_notes, {box: text under the box};
    taken_edges, a set of (from box, to box) the run went through.
    Output: the SVG of the agent flow, in the same colors and frame as the RAG flow.
    """
    width, height = 1050, 430
    box_width, box_height = 140, 40

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
           f'style="display:block;margin:0 auto;max-width:100%" font-family="{FONT}">')
    # Thin frame with square corners around all steps, drawn first so it sits behind them
    svg += '<rect x="10" y="10" width="1030" height="410" fill="none" stroke="#cbd5e1" stroke-width="1"/>'

    # Edges first, so the boxes sit on top of the lines
    for from_box, to_box, points, edge_label in AGENT_EDGES:
        is_taken = (from_box, to_box) in taken_edges
        is_into_off_box = box_states.get(to_box, "idle") == "off"
        svg += arrow(points, is_taken, is_into_off_box)
        if edge_label != "":
            label_x, label_y = AGENT_EDGE_LABEL_POSITIONS[(from_box, to_box)]
            svg += (f'<text x="{label_x}" y="{label_y}" font-size="11" fill="#64748b">{edge_label}</text>')

    for box_name, (box_x, box_y) in AGENT_POSITIONS.items():
        svg += box(box_x, box_y, box_width, box_height, AGENT_LABELS[box_name],
                   box_states.get(box_name, "idle"), RAG_COLORS, box_notes.get(box_name, ""))

    svg += "</svg>"
    return svg
