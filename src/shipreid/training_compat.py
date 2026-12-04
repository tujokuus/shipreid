"""Exact source revisions with identical fixed-epoch training and checkpoint formats."""

FIXED_EPOCH_SOURCES = {
    # Optional early stopping leaves fixed-epoch updates and checkpoint contents intact.
    "6ae4c61a965ebd380cf2e09425b84d1a4d6f77b36dd3747c95052f1944eb8c26":
        "133d54d900eee69ce9c56c795f7858272caed2c5fee7d95503bae5f391317990",
    # Optional geometry leaves pretraining and the existing model paths intact.
    "b8c083819700764af7dba33f7a3bf04213a2f4521a987326db6fe4117bfdff51":
        "133d54d900eee69ce9c56c795f7858272caed2c5fee7d95503bae5f391317990",
    # Optional extra crops leave the default sampler and pretraining intact.
    "a19c25d32263132064e7b3152f213d7bc130ddf9ef3c494b04b397c48a89d26a":
        "133d54d900eee69ce9c56c795f7858272caed2c5fee7d95503bae5f391317990",
}
