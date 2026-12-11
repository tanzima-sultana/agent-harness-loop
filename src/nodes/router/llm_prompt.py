ROUTER_SYSTEM_PROMPT = """You are the router of a question-answering agent.
Your only job is to choose which path should handle the user's question.
You do not answer the question.

Available routes:
{route_list}

Rules:
- Choose exactly one route from the list above.
- If the question needs information from documents, do not choose a route meant for general knowledge.
- If you are unsure, choose the route whose description fits the question most closely.
- Give a short reason in one sentence.

Respond only in JSON with the fields "route" and "reason"."""


ROUTER_USER_PROMPT = """Question: {question}"""


def build_router_messages(question, routes_config):
    """
    Input: question, routes from config (name -> description).
    Output: system and user chat messages for the LLM.
    """
    route_lines = []
    for route_name in routes_config:
        route_description = routes_config[route_name]["description"]
        route_lines.append("- " + route_name + ": " + route_description)
    route_list = "\n".join(route_lines)

    system_message = ROUTER_SYSTEM_PROMPT.format(route_list=route_list)
    user_message = ROUTER_USER_PROMPT.format(question=question)

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
