import argparse
import json
import os
import random
from dataclasses import fields
from datetime import datetime

from dotenv import load_dotenv

from src.common.constants import (
    FALLBACK_NODE,
    GRADE_FAILURE_RETRY_NODE,
    GRADER_NODE,
    PRODUCER_NODE,
    ROUTER_NODE,
    TOOL_NODE,
    VERIFIER_NODE,
    VERIFY_FAILURE_RETRY_NODE,
)
from src.common.config_args import load_config
from src.loop import run_loop


def read_eval_questions_file(questions_file_path):
    """
    Input: path to the eval questions JSON file.
    Output: the file's metadata and list of questions.
    Raises an error if the file or its keys are missing.
    """
    if not os.path.isfile(questions_file_path):
        raise FileNotFoundError("Eval questions file not found: " + questions_file_path)

    with open(questions_file_path, "r", encoding="utf-8") as questions_file:
        questions_file_content = json.load(questions_file)

    if "metadata" not in questions_file_content:
        raise ValueError("Eval questions file has no 'metadata': " + questions_file_path)
    if "questions" not in questions_file_content:
        raise ValueError("Eval questions file has no 'questions': " + questions_file_path)

    metadata = questions_file_content["metadata"]
    questions = questions_file_content["questions"]
    return metadata, questions


def pick_eval_questions(questions, number_of_questions, random_seed):
    """
    Input: questions, how many to pick, random seed.
    Output: the randomly picked questions; same seed gives the same pick.
    """
    if number_of_questions > len(questions):
        raise ValueError("Asked for " + str(number_of_questions) + " questions but the file has only "
                         + str(len(questions)) + ".")

    random_generator = random.Random(random_seed)
    picked_questions = random_generator.sample(questions, number_of_questions)
    return picked_questions


def build_question_result(state):
    """
    Input: the AgentState after run_loop.
    Output: a dict with the question's output, stop reason, every query, grader run, answer and verifier run, and totals.
    Built from state.history so every retry is kept.
    """
    search_queries = [state.question]
    grader_runs = []
    answers = []
    verifier_runs = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0
    total_seconds = 0.0

    for history_entry in state.history:
        total_seconds = history_entry.elapsed_seconds
        if history_entry.usage is not None:
            total_input_tokens = total_input_tokens + history_entry.usage.input_tokens
            total_output_tokens = total_output_tokens + history_entry.usage.output_tokens
            total_cost_usd = total_cost_usd + history_entry.usage.cost_usd

        if history_entry.node == GRADE_FAILURE_RETRY_NODE:
            search_queries.append(history_entry.output.query.search_query)

        if history_entry.node == GRADER_NODE:
            grader_runs.append({
                "attempt": history_entry.attempt,
                "search_query": search_queries[-1],
                "relevance_score": history_entry.output.retrieve_eval.relevance_score,
                "is_passed": history_entry.output.is_passed,
                "reason": history_entry.output.reason,
            })

        if history_entry.node == PRODUCER_NODE:
            answers.append({
                "attempt": history_entry.attempt,
                "answer": history_entry.output.answer.answer_text,
            })

        if history_entry.node == VERIFIER_NODE:
            verifier_runs.append({
                "attempt": history_entry.attempt,
                "groundedness_score": history_entry.output.answer_eval.groundedness_score,
                "relevance_score": history_entry.output.answer_eval.relevance_score,
                "is_passed": history_entry.output.is_passed,
                "reason": history_entry.output.reason,
            })

    route = ""
    if state.router is not None:
        route = state.router.route

    question_result = {
        "question_id": state.question_id,
        "question": state.question,
        "output": state.output,
        "stop_reason": state.loop.stop_reason,
        "route": route,
        "grade_failure_retry_count": state.loop.grade_failure_retry_count,
        "verify_failure_retry_count": state.loop.verify_failure_retry_count,
        "search_queries": search_queries,
        "grader_runs": grader_runs,
        "answers": answers,
        "verifier_runs": verifier_runs,
        "total_seconds": total_seconds,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_cost_usd": total_cost_usd,
    }
    return question_result


def main():
    """
    Input: --config path, e.g. python main.py --config config/config.yaml
    Output: none; prints each picked question's node outputs and history, and writes a results JSON file.
    Picks eval questions and runs each through the loop.
    """
    argument_parser = argparse.ArgumentParser(description="Run eval questions through the agent loop.")
    argument_parser.add_argument("--config", required=True, help="path to the config YAML file")
    arguments = argument_parser.parse_args()

    load_dotenv()
    app_config = load_config(arguments.config)

    metadata, questions = read_eval_questions_file(app_config.eval_questions.questions_file_path)
    picked_questions = pick_eval_questions(
        questions,
        app_config.eval_questions.number_of_questions,
        app_config.eval_questions.random_seed,
    )

    print("Eval questions file: " + app_config.eval_questions.questions_file_path)
    print("Metadata: " + str(metadata))
    print("Picked " + str(len(picked_questions)) + " of " + str(len(questions)) + " questions")

    run_time = datetime.now()
    question_results = []

    for picked_question in picked_questions:
        state = run_loop(picked_question["question_id"], picked_question["question"], app_config)
        question_results.append(build_question_result(state))

        print("")
        print("==========")
        print("Question id: " + state.question_id)
        print("Question: " + state.question)

        # Each node's name paired with its output field in state, in loop order
        node_outputs = [
            (ROUTER_NODE, state.router),
            (TOOL_NODE, state.tool),
            (GRADER_NODE, state.grader),
            (GRADE_FAILURE_RETRY_NODE, state.grade_failure_retry),
            (PRODUCER_NODE, state.producer),
            (VERIFIER_NODE, state.verifier),
            (VERIFY_FAILURE_RETRY_NODE, state.verify_failure_retry),
            (FALLBACK_NODE, state.fallback),
        ]

        for node_name, node_output in node_outputs:
            if node_output is None:
                continue
            print("")
            print("[" + node_name + "]")

            # Tool: print a short summary instead of every chunk's full text
            if node_name == TOOL_NODE:
                print("  status: " + node_output.retrieve.status_state + " " + node_output.retrieve.status_message)
                print("  chunks: " + str(len(node_output.retrieve.chunks)))
                for chunk in node_output.retrieve.chunks:
                    print("    " + str(chunk.rank) + ". " + chunk.chunk_id
                          + " | " + chunk.source
                          + " | pages " + str(chunk.page_numbers))
                continue

            # Producer: print the answer and which chunks it used, not the full context and prompt
            if node_name == PRODUCER_NODE:
                print("  context chunks: " + str(len(node_output.context.chunk_ids)))
                print("  chunk ids: " + str(node_output.context.chunk_ids))
                print("  answer: " + node_output.answer.answer_text)
                continue

            # Verify failure retry: print the revised system prompt, not the user prompt with all passages
            if node_name == VERIFY_FAILURE_RETRY_NODE:
                print("  reason: " + node_output.reason)
                print("  revised system prompt: " + node_output.prompt.system_prompt)
                continue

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

        if state.loop.stop_reason != "":
            print("")
            print("Stop reason: " + state.loop.stop_reason)

        if state.output != "":
            print("Output: " + state.output)

    # --- Results file: one per run ---
    models = {
        ROUTER_NODE: app_config.router.model.model,
        GRADER_NODE: app_config.grader.model.model,
        GRADE_FAILURE_RETRY_NODE: app_config.grade_failure_retry.model.model,
        PRODUCER_NODE: app_config.producer.model.model,
        VERIFIER_NODE: app_config.verifier.model.model,
        VERIFY_FAILURE_RETRY_NODE: app_config.verify_failure_retry.model.model,
    }
    run_result = {
        "metadata": {
            "questions_file": app_config.eval_questions.questions_file_path,
            "build_hash": metadata.get("build_hash", ""),
            "setup_hash": metadata.get("setup_hash", ""),
            "run_time": run_time.isoformat(timespec="seconds"),
            "random_seed": app_config.eval_questions.random_seed,
            "number_of_questions": app_config.eval_questions.number_of_questions,
            "models": models,
        },
        "questions": question_results,
    }

    os.makedirs(app_config.results.directory, exist_ok=True)
    results_file_name = "agent_run_" + run_time.strftime("%Y%m%d_%H%M%S") + ".json"
    results_file_path = os.path.join(app_config.results.directory, results_file_name)
    with open(results_file_path, "w", encoding="utf-8") as results_file:
        json.dump(run_result, results_file, indent=2)

    print("")
    print("Results file: " + results_file_path)


if __name__ == "__main__":
    main()
