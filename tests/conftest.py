import os
import pathlib

import jax

jax.config.update("jax_enable_x64", True)

# Persistent compilation cache: about half the suite's time is XLA compilation
# (devnotes/specs/2026-12-11-condense-test-suite.md). JAX_COMPILATION_CACHE_DIR
# overrides the location.
if not os.environ.get("JAX_COMPILATION_CACHE_DIR"):
    jax.config.update(
        "jax_compilation_cache_dir",
        str(pathlib.Path(__file__).resolve().parents[1] / ".cache" / "jax"),
    )
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
