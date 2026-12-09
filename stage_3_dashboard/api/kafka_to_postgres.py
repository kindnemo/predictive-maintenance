"""Compatibility package for the prediction stream bridge."""
import kafka_to_postgres as _implementation
from kafka_to_postgres import *  # noqa: F401,F403

# Keep legacy import paths monkeypatchable for tests and local integrations.
import sys as _sys
_sys.modules[__name__] = _implementation
