"""Approved execution allowances scoped to a single benchmark question."""
from copy import copy, deepcopy
from dataclasses import replace


def runner_for_question(runner, database_id: str, qa_id: str):
    if (database_id, qa_id) != ("dolphin_orderbook", "dolphin_orderbook-qa-021"):
        return runner
    config = deepcopy(runner.database.runner)
    config["config"].update(result_limit=200000, reject_result_overflow=True)
    scoped = copy(runner)
    scoped.database = replace(runner.database, runner=config)
    return scoped
