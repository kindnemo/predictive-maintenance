"""Compatibility package for the FastAPI application."""
import sys as _sys
import api_server as _implementation
_sys.modules[__name__] = _implementation
