import json
import os
import re
import sys


# Words in Python code that mean it can reach an LLM or the MCP tool
PAID_CODE_KEYWORDS = [
    "src.",
    "llm_client",
    "litellm",
    "call_llm",
    "call_mcp_tool",
    "run_loop",
    "run_tool",
    "run_router",
    "run_grader",
    "run_grade_failure_retry",
    "run_producer",
    "run_verifier",
    "run_verify_failure_retry",
]


def find_paid_call_reason(command):
    """
    Input: one Bash command string.
    Output: a reason string if the command may make paid API calls, otherwise an empty string.
    """
    if re.search(r"\bmain\.py\b", command):
        return "main.py runs the agent loop, which calls every LLM node (some on paid models)."

    if re.search(r"\bpytest\b", command):
        if not re.search(r"-m\s+[\"']?not live", command):
            return "pytest without -m \"not live\" includes the live tests, which call the real models."

    if re.search(r"\bpython[0-9.]*\b", command):
        # Inline Python (python -, python -c, heredoc): check the command text itself
        for keyword in PAID_CODE_KEYWORDS:
            if keyword in command:
                return "Inline Python mentions '" + keyword + "', so it may call an LLM or the MCP tool."

        # A Python script file (other than compare.py): check its contents
        for script_path in re.findall(r"(\S+\.py)\b", command):
            script_path = script_path.strip("\"'")
            if os.path.basename(script_path) == "compare.py":
                continue
            if not os.path.isfile(script_path):
                continue
            with open(script_path, "r", encoding="utf-8", errors="ignore") as script_file:
                script_text = script_file.read()
            for keyword in PAID_CODE_KEYWORDS:
                if keyword in script_text:
                    return "Script " + script_path + " uses '" + keyword + "', so it may call an LLM or the MCP tool."

    return ""


def main():
    """
    Input: the PreToolUse hook payload (JSON) on stdin.
    Output: prints an "ask" decision when the Bash command may make paid API calls; prints nothing otherwise.
    """
    payload = json.load(sys.stdin)
    command = payload.get("tool_input", {}).get("command", "")

    reason = find_paid_call_reason(command)
    if reason == "":
        return

    decision = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": "Paid API guard: " + reason + " Approve only if you want to spend API calls.",
        }
    }
    print(json.dumps(decision))


if __name__ == "__main__":
    main()
