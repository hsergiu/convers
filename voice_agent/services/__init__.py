"""Builtin provider implementations.

Importing any submodule of ``voice_agent.services.<group>`` registers the
contained providers via ``voice_agent.registry.register_provider``. The
registry's ``_autoload_builtins`` step imports each on boot so they're
available without a packaging step.
"""
