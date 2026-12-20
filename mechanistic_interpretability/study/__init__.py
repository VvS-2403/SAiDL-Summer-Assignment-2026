"""Weight-quantisation study: how 8/6/4/3/2-bit weights damage distilgpt2's
layer-3 representations, as seen through a fixed Top-k sparse autoencoder.

Run the whole study with::

    python -m mechanistic_interpretability.study.run_study --out results/quant_study

See ``docs/quantisation_study.md`` for the design and the results.
"""
