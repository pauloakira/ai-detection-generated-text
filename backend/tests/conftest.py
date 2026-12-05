"""Test environment: never load real models or read the dev SSD."""

import os
import tempfile

os.environ["LOAD_MODELS"] = "0"
os.environ.setdefault("MODELS_DIR", tempfile.mkdtemp(prefix="models-"))
os.environ.pop("APP_TOKEN", None)
