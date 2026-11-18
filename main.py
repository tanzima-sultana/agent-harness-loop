import argparse
import os
from dataclasses import fields

from src.common.constants import (
    FALLBACK_NODE,
    GRADER_NODE,
    PRODUCER_NODE,
    RETRY_NODE,
    ROUTER_NODE,
    TOOL_NODE,
    VERIFIER_NODE,
)
from src.config import load_config
from src.loop import run_loop


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "config.yaml")


def main():
    """
    Input: the question as a command-line argument, e.g. python main.py "What is a Python decorator?"
    Output: none; prints each node's output (only nodes that ran) and then the run history.
    Entry point: loads config/config.yaml and runs the question through the loop.
    """
    argument_parser = argparse.ArgumentParser(description="Run one question through the agent loop.")
    argument_parser.add_argument("question", help="the question to ask")
    arguments = argument_parser.parse_args()

    app_config = load_config(CONFIG_FILE_PATH)
    state = run_loop(arguments.question, app_config)

    print("Question: " + state.question)

    # Each node's name paired with its output field in state, in loop order.
    # Shorter alternative (relies on node names matching AgentState field names):
    #     for node_name in ALL_NODES:
    #         node_output = getattr(state, node_name)
    node_outputs = [
        (ROUTER_NODE, state.router),
        (TOOL_NODE, state.tool),
        (GRADER_NODE, state.grader),
        (RETRY_NODE, state.retry),
        (PRODUCER_NODE, state.producer),
        (VERIFIER_NODE, state.verifier),
        (FALLBACK_NODE, state.fallback),
    ]

    for node_name, node_output in node_outputs:
        if node_output is None:
            continue
        print("")
        print("[" + node_name + "]")
        for output_field in fields(node_output):
            field_value = getattr(node_output, output_field.name)
            print("  " + output_field.name + ": " + str(field_value))

    print("")
    print("[history]")
    for history_entry in state.history:
        if history_entry.usage is None:
            usage_text = "no LLM call"
        else:
            usage_text = (history_entry.usage.model
                          + ", " + str(history_entry.usage.input_tokens) + " in / "
                          + str(history_entry.usage.output_tokens) + " out tokens"
                          + ", $" + str(history_entry.usage.cost_usd)
                          + ", LLM " + str(round(history_entry.usage.latency_seconds, 2)) + " s")
        print("  " + history_entry.node
              + " | attempt " + str(history_entry.attempt)
              + " | " + usage_text
              + " | at " + str(round(history_entry.elapsed_seconds, 2)) + " s")


if __name__ == "__main__":
    main()
