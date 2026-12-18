"""Tests run offline: no cloud database, no LLM, and a throwaway data folder."""

import os
import tempfile

os.environ["DATABASE_URL"] = ""
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="nebutex-tests-")
os.environ["APP_PASSWORD"] = "correct horse"
os.environ["API_KEY"] = "test-key"
os.environ["LLM_PROVIDER"] = "ollama"
