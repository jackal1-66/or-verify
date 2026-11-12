"""Stage 1: evaluate language models on natural-language optimisation problems.

Pipeline: ``datasets`` loads a benchmark -> ``prompts`` builds chat messages -> a
``backend`` returns completions -> ``extract`` pulls out the program -> ``sandbox`` runs
it in isolation -> ``scoring`` classifies the outcome -> ``stats`` aggregates pass@k with
bootstrap confidence intervals. ``run`` and ``report`` are the command-line entry points.
"""
