# Makes app/gif/overview.gif: the RAG and the Agent Loop side by side, linked through MCP,
# in the app's soft color theme, with 7 scenes that light up step by step and a caption bar.
# Run once from the repo root:  python app/make_overview_gif.py

import os

from PIL import Image, ImageDraw, ImageFont

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(APP_FOLDER, "gif", "overview.gif")

# Drawn at 2x and scaled down, so lines and text are smooth
SCALE = 2
WIDTH, HEIGHT = 880, 874

BOLD_FONT_PATH = "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
REGULAR_FONT_PATH = "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"

# The app's soft theme (same values as app/diagrams.py and .streamlit/config.toml)
BACKGROUND = "#ffffff"
BOX_FILL = "#eef2ff"
BOX_STROKE = "#a5b4fc"
BOX_TEXT = "#4338ca"
ACTIVE_FILL = "#c7d2fe"
EDGE_IDLE = "#cbd5e1"
EDGE_DONE = "#64748b"
EDGE_LABEL = "#64748b"
GROUP_FILL = "#f8fafc"
GROUP_STROKE = "#e2e8f0"
CAPTION_FILL = "#eef2ff"

STEP_MILLISECONDS = 500
SCENE_START_MILLISECONDS = 500
SCENE_END_MILLISECONDS = 1800

# Each box: (left, top, width, height, label). Same size as the RAG and Agent tabs: 140 x 40,
# and 140 x 52 for a two-line label. "\n" in a label = two lines
BOXES = {
    # RAG column
    "Ingestion": (40, 60, 140, 40, "Ingestion"),
    "Chunking": (40, 134, 140, 40, "Chunking"),
    "Embedding": (40, 208, 140, 40, "Embedding"),
    "Indexing": (40, 282, 140, 40, "Indexing"),
    "Query": (40, 360, 140, 40, "Query"),
    "Retrieval": (40, 434, 140, 40, "Retrieval"),
    "Context": (40, 508, 140, 40, "Context"),
    "Prompt": (40, 582, 140, 40, "Prompt"),
    "Answer": (40, 656, 140, 40, "Answer"),
    "Answer eval": (40, 730, 140, 52, "Answer eval\n(optional)"),
    # Agent Loop column
    "Question": (280, 50, 140, 40, "Question"),
    "Contextualize Question": (280, 126, 140, 52, "Contextualize\nQuestion"),
    "Cache lookup": (280, 214, 140, 40, "Cache lookup"),
    "Cached answer": (520, 214, 140, 40, "Cached answer"),
    "Tool": (280, 294, 140, 40, "Tool: MCP retrieve"),
    "Grader": (280, 374, 140, 40, "Grader"),
    "Grade failure retry": (520, 368, 140, 52, "Grade failure retry\nrewrite query"),
    "Producer": (280, 470, 140, 52, "Producer: context,\nprompt, answer"),
    "Fallback message": (700, 516, 140, 40, "Fallback message"),
    "Verifier": (280, 562, 140, 40, "Verifier"),
    "Verify failure retry": (520, 556, 140, 52, "Verify failure retry\nrevise system prompt"),
    "Verified answer": (280, 658, 140, 40, "Verified answer"),
    "Cache store": (280, 738, 140, 40, "Cache store"),
}

# Boxes drawn with a dashed border (optional steps)
DASHED_BOXES = ["Answer eval"]

# Small grey notes beside boxes: (x, y, text)
NOTES = [
    (426, 146, "only on follow-ups"),
]

# Each edge: (from box, to box, points of the line, label, label position)
EDGES = [
    # RAG: build steps
    ("Ingestion", "Chunking", [(110, 100), (110, 134)], "", None),
    ("Chunking", "Embedding", [(110, 174), (110, 208)], "", None),
    ("Embedding", "Indexing", [(110, 248), (110, 282)], "", None),
    # RAG: the index feeds retrieval (on the left side, clear of the answering steps)
    ("Indexing", "Retrieval", [(40, 302), (30, 302), (30, 454), (40, 454)], "", None),
    # RAG: answering steps
    ("Query", "Retrieval", [(110, 400), (110, 434)], "", None),
    ("Retrieval", "Context", [(110, 474), (110, 508)], "", None),
    ("Context", "Prompt", [(110, 548), (110, 582)], "", None),
    ("Prompt", "Answer", [(110, 622), (110, 656)], "", None),
    ("Answer", "Answer eval", [(110, 696), (110, 730)], "", None),
    # MCP: the agent's tool calls RAG retrieval and gets the chunks back
    ("Tool", "Retrieval", [(280, 308), (220, 308), (220, 448), (180, 448)], "MCP", (226, 294)),
    ("Retrieval", "Tool", [(180, 460), (235, 460), (235, 320), (280, 320)], "", None),
    # Agent Loop
    ("Question", "Contextualize Question", [(350, 90), (350, 126)], "", None),
    ("Contextualize Question", "Cache lookup", [(350, 178), (350, 214)], "", None),
    ("Cache lookup", "Cached answer", [(420, 234), (520, 234)], "hit", (462, 220)),
    ("Cache lookup", "Tool", [(350, 254), (350, 294)], "miss", (356, 268)),
    ("Tool", "Grader", [(350, 334), (350, 374)], "", None),
    ("Grader", "Grade failure retry", [(420, 394), (520, 394)], "fail, retries left", (426, 380)),
    ("Grade failure retry", "Tool", [(590, 368), (590, 314), (420, 314)], "", None),
    ("Grader", "Producer", [(350, 414), (350, 470)], "pass", (356, 446)),
    ("Grader", "Fallback message", [(390, 414), (390, 440), (770, 440), (770, 516)],
     "fail, no retries left", (600, 426)),
    ("Producer", "Verifier", [(350, 522), (350, 562)], "", None),
    ("Verifier", "Verify failure retry", [(420, 582), (520, 582)], "fail, retries left", (426, 568)),
    ("Verify failure retry", "Producer", [(590, 556), (590, 496), (420, 496)], "", None),
    ("Verifier", "Verified answer", [(350, 602), (350, 658)], "pass", (356, 636)),
    ("Verifier", "Fallback message", [(390, 602), (390, 630), (770, 630), (770, 556)],
     "fail, no retries left", (600, 616)),
    ("Verified answer", "Cache store", [(350, 698), (350, 738)], "", None),
]

# Group frames: (left, top, right, bottom, title, extra section labels as (x, y, text))
GROUPS = [
    (20, 14, 200, 810, "RAG", [(40, 44, "Built in advance"), (40, 344, "Answering (live)")]),
    (260, 14, 860, 810, "Agent Loop", []),
]

# Grey dashed look of a step that is turned off (same values as OFF_COLORS in app/diagrams.py)
OFF_FILL = "#f1f5f9"
OFF_STROKE = "#cbd5e1"
OFF_TEXT = "#94a3b8"

AGENT_START = ["Question", "Contextualize Question", "Cache lookup"]
AGENT_RETRIEVE = ["Tool", "Retrieval", "Tool", "Grader"]

# The 7 scenes: caption and the boxes in the order they light up (a box can light again, e.g. on a retry)
SCENES = [
    ("RAG path",
     ["Ingestion", "Chunking", "Embedding", "Indexing", "Query", "Retrieval", "Context", "Prompt", "Answer",
      "Answer eval"]),
    ("Agent: cache hit",
     AGENT_START + ["Cached answer"]),
    ("Agent: cache miss, grader pass, verifier pass",
     AGENT_START + AGENT_RETRIEVE + ["Producer", "Verifier", "Verified answer", "Cache store"]),
    ("Agent: grader fail, query rewritten, retrieved again",
     AGENT_START + AGENT_RETRIEVE + ["Grade failure retry"] + AGENT_RETRIEVE
     + ["Producer", "Verifier", "Verified answer", "Cache store"]),
    ("Agent: verifier fail, system prompt revised, answered again",
     AGENT_START + AGENT_RETRIEVE + ["Producer", "Verifier", "Verify failure retry", "Producer", "Verifier",
                                     "Verified answer", "Cache store"]),
    ("Agent: grader fail, no retries left, fallback",
     AGENT_START + AGENT_RETRIEVE + ["Grade failure retry"] + AGENT_RETRIEVE + ["Fallback message"]),
    ("Agent: verifier fail, no retries left, fallback",
     AGENT_START + AGENT_RETRIEVE + ["Producer", "Verifier", "Verify failure retry", "Producer", "Verifier",
                                     "Fallback message"]),
]

# Edges that light together with a box, besides the edge from the box before it
EXTRA_EDGES_WHEN_LIT = {
    "Retrieval": [("Indexing", "Retrieval")],
}


def scaled(value):
    """
    Input: a length or coordinate at 1x.
    Output: the same at the drawing scale.
    """
    return value * SCALE


def draw_dashed_line(draw, start, end, color, width):
    """
    Input: the drawing, start and end points (2x, horizontal or vertical), color, line width.
    Output: none; draws the line as dashes.
    """
    dash_length = scaled(6)
    gap_length = scaled(4)
    (start_x, start_y), (end_x, end_y) = start, end
    line_length = abs(end_x - start_x) + abs(end_y - start_y)
    step_x = 0
    step_y = 0
    if end_x != start_x:
        step_x = 1 if end_x > start_x else -1
    if end_y != start_y:
        step_y = 1 if end_y > start_y else -1
    position = 0
    while position < line_length:
        dash_end = min(position + dash_length, line_length)
        draw.line([(start_x + step_x * position, start_y + step_y * position),
                   (start_x + step_x * dash_end, start_y + step_y * dash_end)], fill=color, width=width)
        position = dash_end + gap_length


def draw_box(draw, fonts, box_name, state):
    """
    Input: the drawing, the fonts, the box name, its state "idle", "active", "done" or "off".
    Output: none; draws the box in the app's soft theme with its centered label.
    """
    left, top, width, height, label = BOXES[box_name]
    box_rect = [scaled(left), scaled(top), scaled(left + width), scaled(top + height)]
    fill = BOX_FILL
    stroke = BOX_STROKE
    text_color = BOX_TEXT
    border_width = int(scaled(1.5))
    is_dashed = box_name in DASHED_BOXES
    if state == "off":
        fill = OFF_FILL
        stroke = OFF_STROKE
        text_color = OFF_TEXT
        is_dashed = True
    if state == "done":
        border_width = int(scaled(2.5))
    if state == "active":
        fill = ACTIVE_FILL
        border_width = int(scaled(2.5))
        glow_rect = [scaled(left - 5), scaled(top - 5), scaled(left + width + 5), scaled(top + height + 5)]
        draw.rounded_rectangle(glow_rect, radius=scaled(14), fill="#e0e7ff")

    if is_dashed:
        draw.rounded_rectangle(box_rect, radius=scaled(10), fill=fill)
        right = scaled(left + width)
        bottom = scaled(top + height)
        corner = scaled(10)
        draw_dashed_line(draw, (box_rect[0] + corner, box_rect[1]), (right - corner, box_rect[1]), stroke, border_width)
        draw_dashed_line(draw, (box_rect[0] + corner, bottom), (right - corner, bottom), stroke, border_width)
        draw_dashed_line(draw, (box_rect[0], box_rect[1] + corner), (box_rect[0], bottom - corner), stroke, border_width)
        draw_dashed_line(draw, (right, box_rect[1] + corner), (right, bottom - corner), stroke, border_width)
    else:
        draw.rounded_rectangle(box_rect, radius=scaled(10), fill=fill, outline=stroke, width=int(border_width))

    label_lines = label.split("\n")
    line_height = scaled(15)
    first_line_center_y = scaled(top + height / 2) - (len(label_lines) - 1) * line_height / 2
    for line_index, label_line in enumerate(label_lines):
        center_x = scaled(left + width / 2)
        center_y = first_line_center_y + line_index * line_height
        draw.text((center_x, center_y), label_line, fill=text_color, font=fonts["box"], anchor="mm")


def draw_edge(draw, fonts, points, label, label_position, is_lit):
    """
    Input: the drawing, the fonts, the line's points (1x), its label and label position, True if the run passed it.
    Output: none; draws the line with an arrow head at its last point, and its label.
    """
    color = EDGE_DONE if is_lit else EDGE_IDLE
    width = scaled(2.5) if is_lit else scaled(1.5)
    scaled_points = []
    for point_x, point_y in points:
        scaled_points.append((scaled(point_x), scaled(point_y)))
    draw.line(scaled_points, fill=color, width=int(width), joint="curve")

    (from_x, from_y), (to_x, to_y) = scaled_points[-2], scaled_points[-1]
    head = scaled(9)
    half = scaled(5)
    if to_x > from_x:
        arrow_head = [(to_x, to_y), (to_x - head, to_y - half), (to_x - head, to_y + half)]
    elif to_x < from_x:
        arrow_head = [(to_x, to_y), (to_x + head, to_y - half), (to_x + head, to_y + half)]
    elif to_y > from_y:
        arrow_head = [(to_x, to_y), (to_x - half, to_y - head), (to_x + half, to_y - head)]
    else:
        arrow_head = [(to_x, to_y), (to_x - half, to_y + head), (to_x + half, to_y + head)]
    draw.polygon(arrow_head, fill=color)

    if label != "":
        label_x, label_y = label_position
        draw.text((scaled(label_x), scaled(label_y)), label, fill=EDGE_LABEL, font=fonts["edge"])


def draw_frame(fonts, box_states, lit_edges, caption, box_notes=None):
    """
    Input: the fonts; {box: state}; the set of lit edges (from box, to box); the caption text;
    optional {box: note}, such as its time, written just under the box's left edge.
    Output: one frame as a 1x RGB image.
    """
    image = Image.new("RGB", (scaled(WIDTH), scaled(HEIGHT)), BACKGROUND)
    draw = ImageDraw.Draw(image)

    for left, top, right, bottom, title, section_labels in GROUPS:
        draw.rounded_rectangle([scaled(left), scaled(top), scaled(right), scaled(bottom)], radius=scaled(14),
                               fill=GROUP_FILL, outline=GROUP_STROKE, width=int(scaled(1.5)))
        draw.text((scaled(left + 16), scaled(top + 8)), title, fill=BOX_TEXT, font=fonts["title"])
        for label_x, label_y, label_text in section_labels:
            draw.text((scaled(label_x), scaled(label_y)), label_text, fill=EDGE_LABEL, font=fonts["section"])

    for from_box, to_box, points, label, label_position in EDGES:
        draw_edge(draw, fonts, points, label, label_position, (from_box, to_box) in lit_edges)

    for box_name in BOXES:
        draw_box(draw, fonts, box_name, box_states.get(box_name, "idle"))

    for note_x, note_y, note_text in NOTES:
        draw.text((scaled(note_x), scaled(note_y)), note_text, fill=EDGE_LABEL, font=fonts["edge"])

    # Notes under boxes: left-aligned, so they stay clear of the arrow down the box's center
    if box_notes is not None:
        for box_name in box_notes:
            left, top, width, height, label = BOXES[box_name]
            draw.text((scaled(left + 2), scaled(top + height + 3)), box_notes[box_name], fill=EDGE_LABEL,
                      font=fonts["edge"])

    caption_rect = [scaled(20), scaled(824), scaled(860), scaled(860)]
    draw.rounded_rectangle(caption_rect, radius=scaled(10), fill=CAPTION_FILL, outline=BOX_STROKE, width=int(scaled(1.5)))
    draw.text((scaled(440), scaled(842)), caption, fill=BOX_TEXT, font=fonts["caption"], anchor="mm")

    return image.resize((WIDTH, HEIGHT), Image.LANCZOS)


def build_frames(fonts):
    """
    Input: the fonts.
    Output: the frames and each frame's duration in milliseconds, for all 7 scenes in order.
    """
    edge_keys = set()
    for from_box, to_box, points, label, label_position in EDGES:
        edge_keys.add((from_box, to_box))

    frames = []
    durations = []
    for caption, box_order in SCENES:
        box_states = {}
        lit_edges = set()
        frames.append(draw_frame(fonts, box_states, lit_edges, caption))
        durations.append(SCENE_START_MILLISECONDS)

        previous_box = ""
        for box_name in box_order:
            if (previous_box, box_name) in edge_keys:
                lit_edges.add((previous_box, box_name))
            for extra_edge in EXTRA_EDGES_WHEN_LIT.get(box_name, []):
                if box_states.get(extra_edge[0], "idle") == "done":
                    lit_edges.add(extra_edge)
            if previous_box != "":
                box_states[previous_box] = "done"
            box_states[box_name] = "active"
            frames.append(draw_frame(fonts, box_states, lit_edges, caption))
            durations.append(STEP_MILLISECONDS)
            previous_box = box_name

        box_states[previous_box] = "done"
        frames.append(draw_frame(fonts, box_states, lit_edges, caption))
        durations.append(SCENE_END_MILLISECONDS)
    return frames, durations


def load_fonts():
    """
    Input: none.
    Output: the fonts used by draw_frame, at the drawing scale.
    """
    fonts = {
        "box": ImageFont.truetype(BOLD_FONT_PATH, scaled(13)),
        "title": ImageFont.truetype(BOLD_FONT_PATH, scaled(15)),
        "section": ImageFont.truetype(BOLD_FONT_PATH, scaled(11)),
        "edge": ImageFont.truetype(REGULAR_FONT_PATH, scaled(10)),
        "caption": ImageFont.truetype(BOLD_FONT_PATH, scaled(14)),
    }
    return fonts


def main():
    """
    Input: none.
    Output: none; writes app/gif/overview.gif (loops forever).
    """
    fonts = load_fonts()
    frames, durations = build_frames(fonts)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    frames[0].save(OUTPUT_PATH, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print("Wrote " + OUTPUT_PATH + ": " + str(len(frames)) + " frames, " + str(sum(durations) / 1000) + " s")


if __name__ == "__main__":
    main()
