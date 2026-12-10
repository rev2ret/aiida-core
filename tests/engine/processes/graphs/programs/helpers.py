###########################################################################
# Copyright (c), The AiiDA team. All rights reserved.                     #
# This file is part of the AiiDA code.                                    #
#                                                                         #
# The code is hosted on GitHub at https://github.com/aiidateam/aiida-core #
# For further information on the license, see the LICENSE.txt file        #
# For further information please visit http://www.aiida.net               #
###########################################################################
"""Helper task declarations and the graphs that call them."""

from aiida.engine import dataflow, graph, task
from tests.engine.processes.graphs.programs.tasks import add, is_positive


@task(helper=True)
def double(value: int) -> int:
    """Return twice the value."""
    return 2 * value


@task(helper=True)
def halve(value: int) -> int:
    """Return half the value, rounded down."""
    return value // 2


@task(helper=True)
def is_even(value: int) -> bool:
    """Return whether the value is even."""
    return value % 2 == 0


@task
def double_task(value: int) -> int:
    """Return twice the value, as a function task."""
    return 2 * value


@graph
def doubled(value: int) -> int:
    """Pass the result of two chained helpers to a task."""
    first = double(value=value)
    second = double(value=first)
    return add(x=second, y=1)


@graph
def doubled_by_tasks(value: int) -> int:
    """Chain function tasks in place of the helpers of `doubled`."""
    first = double_task(value=value)
    second = double_task(value=first)
    return add(x=second, y=1)


@graph
def doubled_after_task(value: int) -> int:
    """Call a helper between two function tasks."""
    first = add(x=value, y=1)
    second = double(value=first)
    return add(x=second, y=1)


@graph
def halving(value: int, condition: bool) -> int:
    """Halve the value in a loop body until it reaches zero; a task stores each half as carried state."""
    while condition:
        value = add(x=halve(value=value), y=0)
        condition = is_positive(value=value)
    return value


@graph
def branch_on_helper(value: int) -> int:
    """Select a branch arm on a helper result."""
    if is_even(value=value):
        result = add(x=value, y=1)
    else:
        result = add(x=value, y=10)
    return result


@graph
def returns_helper_result(value: int) -> int:
    """Return a helper result as a graph output."""
    return double(value=value)


@graph
def sequential_helpers(value: int) -> int:
    """Call a helper outside `dataflow()`."""
    first = double(value=value)
    return add(x=first, y=value)


@graph
def parallel_helpers(value: int) -> int:
    """Call a helper inside `dataflow()`."""
    with dataflow():
        first = double(value=value)
        second = add(x=value, y=1)
    return add(x=first, y=second)


@graph
def branch_on_number(value: int) -> int:
    """Select a branch arm on a helper result that is a number."""
    if double(value=value):
        result = add(x=value, y=1)
    else:
        result = add(x=value, y=10)
    return result
