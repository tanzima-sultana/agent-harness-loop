import contextlib
import os
import sys
import uuid

import yaml
from dotenv import load_dotenv


@contextlib.contextmanager
def inside_folder(folder_path):
    """
    Input: a folder path.
    What it does: runs the block with that folder as the working folder, then goes back.
    RAG-Eval's configs use paths relative to its own root, so its code runs from there.
    """
    previous_folder = os.getcwd()
    os.chdir(folder_path)
    try:
        yield
    finally:
        os.chdir(previous_folder)


class RagBackend:
    def __init__(self, rag_eval_root, rag_ask_config):
        """
        Input: the RAG-Eval repo root; its ask config path, relative to that root.
        What it does: loads RAG-Eval's .env and builds its Pipeline once with the best setup named in the ask config.
        """
        self.rag_eval_root = os.path.abspath(rag_eval_root)
        if not os.path.isdir(self.rag_eval_root):
            raise FileNotFoundError("RAG-Eval folder not found: " + self.rag_eval_root
                                    + ". Set rag_eval_root in .streamlit/secrets.toml.")

        # RAG-Eval imports its modules from its src folder (scripts set PYTHONPATH=src)
        rag_src_path = os.path.join(self.rag_eval_root, "src")
        if rag_src_path not in sys.path:
            sys.path.append(rag_src_path)

        load_dotenv(os.path.join(self.rag_eval_root, ".env"))

        with inside_folder(self.rag_eval_root):
            with open(rag_ask_config, "r", encoding="utf-8") as ask_config_file:
                ask_config = yaml.safe_load(ask_config_file)
            self.setup_path = ask_config["inputs"]["setup_path"]
            pipeline_config_path = ask_config["inputs"]["pipeline_config_path"]

            from rag.serving.pipeline import Pipeline
            self.pipeline = Pipeline(pipeline_config_path, self.setup_path)

    def ask(self, question, run_answer_eval, use_cache):
        """
        Input: the question text; True to also judge the answer (paid judge calls); True to read and save the cache.
        Output: RAG-Eval's Response for the question.
        """
        question_id = str(uuid.uuid4())
        with inside_folder(self.rag_eval_root):
            response = self.pipeline.invoke(question_id, question, run_answer_eval=run_answer_eval,
                                            use_cache=use_cache)
        return response
