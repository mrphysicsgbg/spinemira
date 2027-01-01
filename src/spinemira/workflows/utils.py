"""Utilities for composing Pydra workflows."""

import logging
from pathlib import Path

from pydra.compose import python


logger = logging.getLogger(__name__)


def make_error_tolerant_workflow_task(workflow_type):
    """Create a task that catches failures from a Pydra workflow.

    Parameters
    ----------
    workflow_type : type
        Pydra workflow definition to execute. Its constructor must not have a
        parameter named ``failure_context``.

    Returns
    -------
    pydra.compose.python.Task
        Task definition accepting the workflow's inputs and a required
        ``failure_context`` path. Its ``result`` output is a dictionary of
        workflow output names and values, or an empty dictionary on failure.

    Notes
    -----
    The task logs exceptions with ``failure_context`` and runs the wrapped
    workflow with the debug worker in a cache under its working directory.
    Because a caught failure is a successful task result, Pydra can cache it.
    Force a rerun and propagate it to child tasks to retry such failures.
    """
    import attrs
    import inspect

    constructor = attrs.fields(workflow_type).constructor.default

    def run_safely(**inputs):
        failure_context = inputs.pop("failure_context")
        try:
            result = workflow_type(**inputs)(
                worker="debug", cache_root=Path.cwd() / "processing_cache"
            )
            return {
                field.name: getattr(result, field.name)
                for field in attrs.fields(type(result))
            }
        except Exception:
            logger.exception(
                "Workflow %s failed for %s", workflow_type.__name__, failure_context
            )
            return {}

    signature = inspect.signature(constructor)
    run_safely.__signature__ = signature.replace(
        parameters=[
            *signature.parameters.values(),
            inspect.Parameter(
                "failure_context", inspect.Parameter.KEYWORD_ONLY, annotation=Path
            ),
        ],
        return_annotation=dict,
    )
    run_safely.__annotations__ = {
        **constructor.__annotations__,
        "failure_context": Path,
        "return": dict,
    }
    return python.define(run_safely, outputs=["result"])
