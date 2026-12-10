"""
Compatibility entry point for the EuroSAT-MS API.

The actual API implementation is maintained in main.py.
The PCA model loader is maintained in inference.py.
"""

from app.main import app

__all__ = ["app"]