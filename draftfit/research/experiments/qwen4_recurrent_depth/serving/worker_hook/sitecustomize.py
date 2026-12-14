"""Load the selected source patch in worker processes of the native server."""

import os

if engine := os.environ.get("LOOPED_QWEN4_ENGINE"):
    from engine_patches import install

    install(engine)
