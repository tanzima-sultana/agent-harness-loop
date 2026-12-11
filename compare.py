import argparse
import json
import os

import yaml


def read_compare_config(config_file_path):
    """
    Input: path to config/compare_config.yaml.
    Output: the results file path and the answer evals file path.
    Raises an error if the file or a key is missing.
    """
    if not os.path.isfile(config_file_path):
        raise FileNotFoundError("Compare config file not found: " + config_file_path)

    with open(config_file_path, "r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)

    if raw_config is None:
        raise ValueError("Compare config file is empty: " + config_file_path)
    if "results_file_path" not in raw_config:
        raise ValueError("Compare config is missing 'results_file_path'.")
    if "answer_evals_file_path" not in raw_config:
        raise ValueError("Compare config is missing 'answer_evals_file_path'.")

    return raw_config["results_file_path"], raw_config["answer_evals_file_path"]


def read_questions_json_file(file_path, file_label):
    """
    Input: path to a JSON file with metadata and questions, and a label for error messages.
    Output: the file's metadata and list of questions.
    Raises an error if the file or its keys are missing.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(file_label + " file not found: " + file_path)

    with open(file_path, "r", encoding="utf-8") as json_file:
        file_content = json.load(json_file)

    if "metadata" not in file_content:
        raise ValueError(file_label + " file has no 'metadata': " + file_path)
    if "questions" not in file_content:
        raise ValueError(file_label + " file has no 'questions': " + file_path)

    return file_content["metadata"], file_content["questions"]


def match_questions(agent_questions, rag_questions):
    """
    Input: the agent's question results and the RAG's answer evals.
    Output: a list of (agent question, RAG question) pairs, in the agent's order.
    Only questions the agent ran are kept; raises an error if one is not in the answer evals.
    """
    rag_questions_by_id = {}
    for rag_question in rag_questions:
        rag_questions_by_id[rag_question["question_id"]] = rag_question

    question_pairs = []
    for agent_question in agent_questions:
        question_id = agent_question["question_id"]
        if question_id not in rag_questions_by_id:
            raise ValueError("Question id '" + question_id + "' is not in the answer evals file.")
        question_pairs.append((agent_question, rag_questions_by_id[question_id]))

    return question_pairs


def format_model_usage(model_usage):
    """
    Input: a RAG model usage dict (llm_model, tokens, cost, cache hit).
    Output: one line of text describing it.
    """
    return (str(model_usage.get("llm_model", ""))
            + " (in " + str(model_usage.get("input_tokens", "")) + " / out " + str(model_usage.get("output_tokens", "")) + " tokens"
            + ", $" + str(model_usage.get("cost_usd", ""))
            + ", cache hit " + str(model_usage.get("cache_hit", "")) + ")")


def print_rag_block(rag_question):
    """
    Input: one question from the answer evals file.
    Output: none; prints the RAG's answer, answer eval, latency, models and cost.
    """
    print("[RAG]")
    print("  answer: " + str(rag_question.get("generated_answer", "")))

    answer_eval_parts = []
    for score_name, score_value in rag_question.get("answer_eval", {}).items():
        answer_eval_parts.append(score_name + " " + str(score_value))
    print("  answer_eval: " + ", ".join(answer_eval_parts))

    latency_parts = []
    for latency_name, latency_value in rag_question.get("latency", {}).items():
        latency_parts.append(latency_name + " " + str(round(latency_value, 4)))
    print("  latency (s): " + ", ".join(latency_parts))

    print("  query model: " + format_model_usage(rag_question.get("query_model", {})))
    print("  answer model: " + format_model_usage(rag_question.get("answer_model", {})))
    print("  cost (USD): " + str(rag_question.get("cost_usd", "")))


def print_agent_block(agent_question):
    """
    Input: one question from the agent's results file.
    Output: none; prints the agent's output, stop reason, retries, every query, grader run, answer and verifier run, and totals.
    """
    print("[Agent]")
    print("  output: " + agent_question["output"])
    print("  stop reason: " + agent_question["stop_reason"] + "   route: " + agent_question["route"])
    print("  retries: grade " + str(agent_question["grade_failure_retry_count"])
          + ", verify " + str(agent_question["verify_failure_retry_count"]))

    print("  search queries:")
    query_number = 0
    for search_query in agent_question["search_queries"]:
        print("    " + str(query_number) + ": " + search_query)
        query_number = query_number + 1

    print("  grader runs:")
    for grader_run in agent_question["grader_runs"]:
        if grader_run["is_passed"]:
            pass_text = "passed"
        else:
            pass_text = "failed"
        print("    attempt " + str(grader_run["attempt"])
              + ": relevance " + str(grader_run["relevance_score"])
              + ", " + pass_text
              + ", reason " + grader_run["reason"])

    print("  answers:")
    for answer in agent_question["answers"]:
        print("    attempt " + str(answer["attempt"]) + ": " + answer["answer"])

    print("  verifier runs:")
    for verifier_run in agent_question["verifier_runs"]:
        if verifier_run["is_passed"]:
            pass_text = "passed"
        else:
            pass_text = "failed"
        print("    attempt " + str(verifier_run["attempt"])
              + ": groundedness " + str(verifier_run["groundedness_score"])
              + ", relevance " + str(verifier_run["relevance_score"])
              + ", " + pass_text
              + ", reason " + verifier_run["reason"])

    print("  latency (s): " + str(round(agent_question["total_seconds"], 2))
          + "   tokens in/out: " + str(agent_question["total_input_tokens"]) + " / " + str(agent_question["total_output_tokens"])
          + "   cost (USD): " + str(agent_question["total_cost_usd"]))


def main():
    """
    Input: --config path, e.g. python compare.py --config config/compare_config.yaml
    Output: none; prints the RAG and agent results side by side for each question the agent ran.
    Shows the values only; no analysis.
    """
    argument_parser = argparse.ArgumentParser(description="Show the RAG and agent results for the same questions.")
    argument_parser.add_argument("--config", required=True, help="path to the compare config YAML file")
    arguments = argument_parser.parse_args()

    results_file_path, answer_evals_file_path = read_compare_config(arguments.config)
    agent_metadata, agent_questions = read_questions_json_file(results_file_path, "Results")
    rag_metadata, rag_questions = read_questions_json_file(answer_evals_file_path, "Answer evals")
    question_pairs = match_questions(agent_questions, rag_questions)

    print("Results file: " + results_file_path)
    print("Answer evals file: " + answer_evals_file_path)
    print("")
    print("                 RAG                 Agent")
    print("build_hash       " + str(rag_metadata.get("build_hash", "")).ljust(20) + str(agent_metadata.get("build_hash", "")))
    print("setup_hash       " + str(rag_metadata.get("setup_hash", "")).ljust(20) + str(agent_metadata.get("setup_hash", "")))

    for agent_question, rag_question in question_pairs:
        print("")
        print("==========")
        print("Question id: " + agent_question["question_id"])
        print("Question: " + agent_question["question"])
        print("Ground truth: " + str(rag_question.get("ground_truth_answer", "")))
        print("")
        print_rag_block(rag_question)
        print("")
        print_agent_block(agent_question)


if __name__ == "__main__":
    main()
