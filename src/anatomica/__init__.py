"""Anatomica: a local-first transformer inspection workbench."""

__version__ = "0.1.0"

METRIC_DEFINITION = (
    "logit_diff = logit(target) - logit(alternative) at the final token position; "
    "delta = metric(intervened run) - metric(unmodified corrupted/original run). "
    "Raw deltas only; no normalisation by the clean/corrupt gap."
)
