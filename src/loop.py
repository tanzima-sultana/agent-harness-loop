from src.state import AgentState


def run_loop(question_id, question, app_config):
    """
    Input: the question id and question from the eval questions file, and the AppConfig.
    Output: the AgentState for this question.
    Creates the state; nodes are added here one at a time and only this function writes to state.
    """
    state = AgentState(question_id=question_id, question=question)

    return state
