import dataclasses
import os
import uuid

from dotenv import load_dotenv

from src.common.config_args import load_config
from src.loop import run_loop

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
AGENT_ROOT = os.path.dirname(APP_FOLDER)


class AgentBackend:
    """
    Input: none; reads this repo's .env and config/config.yaml.
    Output: an object whose ask() runs one question through the agent loop.
    """

    def __init__(self):
        """
        Input: none.
        Output: none; loads this repo's .env (only keys not set yet) and the agent config once.
        """
        load_dotenv(os.path.join(AGENT_ROOT, ".env"))
        self.app_config = load_config(os.path.join(AGENT_ROOT, "config", "config.yaml"))

    def ask(self, question, use_cache):
        """
        Input: the question text; True to use the semantic answer cache.
        Output: the AgentState after run_loop.
        Runs the loop on a copy of the config with cache.enabled set from the toggle; src/ is not changed.
        """
        cache_config = dataclasses.replace(self.app_config.cache, enabled=use_cache)
        run_config = dataclasses.replace(self.app_config, cache=cache_config)
        question_id = "q_" + uuid.uuid4().hex[:8]
        state = run_loop(question_id, question, run_config)
        return state
