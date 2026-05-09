"""Speaker-verification providers.

The ``null`` provider (always-accepts) is the default — speaker
verification is opt-in. Real implementations (ECAPA-TDNN, pyannote)
should land as separate providers backed by an embedding model + an
enrollment file at a configured path.
"""
