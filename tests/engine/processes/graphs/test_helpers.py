###########################################################################
# Copyright (c), The AiiDA team. All rights reserved.                     #
# This file is part of the AiiDA code.                                    #
#                                                                         #
# The code is hosted on GitHub at https://github.com/aiidateam/aiida-core #
# For further information on the license, see the LICENSE.txt file        #
# For further information please visit http://www.aiida.net               #
###########################################################################
"""Helper tasks: plain function calls within the graph step, without a process or a node."""

import json
import re
import typing as t

import pytest

from aiida import orm
from aiida.calculations.arithmetic.add import ArithmeticAddCalculation
from aiida.common.exceptions import GraphTypeCheckError, GraphValidationError
from aiida.common.links import LinkType
from aiida.common.processes import ProcessState
from aiida.engine import GraphHandle, graph, run_get_node, task
from aiida.engine.persistence import AiidaCheckpointPersister
from aiida.engine.processes.graphs.ir import GraphIR, HelperCall
from aiida.engine.processes.graphs.port_declarations import LeafType, NamespaceType
from aiida.engine.processes.graphs.process import GraphProcess
from aiida.engine.processes.graphs.results import Result
from aiida.engine.processes.graphs.run import GraphRun
from aiida.engine.processes.states import Continue
from aiida.engine.runners import Runner
from aiida.workflows.arithmetic.multiply_add import MultiplyAddWorkChain
from tests.engine.processes.graphs.programs import helpers as programs
from tests.engine.processes.graphs.programs.port_models import AddBundle
from tests.engine.processes.graphs.programs.results import DivisionErrors

CREATED, RUNNING, FINISHED = (ProcessState.CREATED, ProcessState.RUNNING, ProcessState.FINISHED)


def _called(node: orm.ProcessNode) -> dict[str, orm.ProcessNode]:
    """Return the processes a graph called, by call-link label."""
    return {link.link_label: link.node for link in node.base.links.get_outgoing(link_type=LinkType.CALL).all()}


def _call_labels(node: orm.ProcessNode) -> list[str]:
    """Return the sorted call-link labels of the processes a graph called, one per call."""
    return sorted(node.base.links.get_outgoing(link_type=LinkType.CALL).all_link_labels())


def test_helper_call_site_roundtrip() -> None:
    """A helper call site lowers to a `HelperCall` step with a plain result type and survives storage."""
    body = programs.doubled.build()
    assert [(type(step).__name__, step.name) for step in body.steps] == [
        ('HelperCall', 'double'),
        ('HelperCall', 'double_2'),
        ('TaskCall', 'add'),
    ]
    helper = body.step('double')
    assert isinstance(helper, HelperCall)
    assert helper.to_dict()['kind'] == 'helper'
    assert helper.output_type == NamespaceType(fields=(('result', LeafType(types=(int,))),))
    assert GraphIR.from_dict(json.loads(json.dumps(body.to_dict()))) == body


@pytest.mark.usefixtures('aiida_profile_clean')
def test_helper_runs_without_process() -> None:
    """A helper creates no process node and no call link; its result enters a task as an input node without creator."""
    process_count = orm.QueryBuilder().append(orm.ProcessNode).count()
    outputs, node = run_get_node(programs.doubled, value=2)
    assert node.is_finished_ok
    assert outputs['result'].value == 9
    called = _called(node)
    assert list(called) == ['add']
    assert orm.QueryBuilder().append(orm.ProcessNode).count() == process_count + 2
    received = called['add'].inputs.x
    assert received.value == 8
    assert received.creator is None


@pytest.mark.usefixtures('aiida_profile_clean')
@pytest.mark.parametrize(
    ('declaration', 'steps'),
    [
        pytest.param(programs.doubled, 1, id='helpers'),
        pytest.param(programs.doubled_by_tasks, 3, id='function-tasks'),
    ],
)
def test_helpers_add_no_transition_or_checkpoint(
    runner: Runner, monkeypatch: pytest.MonkeyPatch, declaration: GraphHandle[..., int], steps: int
) -> None:
    """Helpers run within the step that starts the next task; each function task adds a transition and checkpoint."""
    events: list[tuple[str, ProcessState | None, ProcessState]] = []
    on_entered = GraphProcess.on_entered

    def record_transition(process: GraphProcess, from_state: t.Any) -> None:
        events.append(('enter', None if from_state is None else from_state.LABEL, process.state))
        on_entered(process, from_state)

    persister = AiidaCheckpointPersister()
    save_checkpoint = persister.save_checkpoint

    def record_checkpoint(process: t.Any, *args: t.Any, **kwargs: t.Any) -> None:
        if isinstance(process, GraphProcess):
            events.append(('checkpoint', None, process.state))
        save_checkpoint(process, *args, **kwargs)

    monkeypatch.setattr(GraphProcess, 'on_entered', record_transition)
    monkeypatch.setattr(persister, 'save_checkpoint', record_checkpoint)
    monkeypatch.setattr(runner, '_persister', persister)
    process = GraphProcess(inputs=declaration.get_launch_inputs(value=2), runner=runner)
    try:
        process.execute()
        assert process.outputs['result'].value == 9
    finally:
        process.close()
    running = [('enter', RUNNING, RUNNING), ('checkpoint', None, RUNNING)] * steps
    assert events == [
        ('enter', None, CREATED),
        ('checkpoint', None, CREATED),
        ('enter', CREATED, RUNNING),
        ('checkpoint', None, RUNNING),
        *running,
        ('enter', RUNNING, FINISHED),
    ]


@pytest.mark.usefixtures('aiida_profile_clean')
def test_helper_in_loop_body() -> None:
    """A helper in a loop body runs in every iteration, and only the function tasks of the body leave call links."""
    outputs, node = run_get_node(programs.halving, value=8, condition=True)
    assert node.is_finished_ok
    assert outputs['result'].value == 0
    called = _called(node)
    assert sorted(called) == [
        f'loop_1_iteration_{index}__{name}' for index in range(4) for name in ('add', 'is_positive')
    ]
    assert [called[f'loop_1_iteration_{index}__add'].inputs.x.value for index in range(4)] == [4, 2, 1, 0]


@pytest.mark.usefixtures('aiida_profile_clean')
@pytest.mark.parametrize(('value', 'result'), [(4, 5), (3, 13)])
def test_helper_selects_branch(value: int, result: int) -> None:
    """A boolean helper result selects a branch arm."""
    outputs, node = run_get_node(programs.branch_on_helper, value=value)
    assert outputs['result'].value == result
    arm = 'if' if value == 4 else 'else'
    assert _call_labels(node) == [f'branch_1__{arm}__add']


@pytest.mark.usefixtures('aiida_profile_clean')
def test_resume_before_checkpoint_reruns_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """A graph that resumes from a checkpoint taken before a helper ran calls the helper again.

    The run state holds helper results only from the checkpoint after the helper ran, so a crash
    in between loses them; the function tasks completed before the checkpoint do not run again.
    """
    calls: list[str] = []
    call_helper = GraphRun._call_helper

    def record(run: GraphRun, step: HelperCall, inputs: dict[str, t.Any]) -> None:
        calls.append(step.name)
        call_helper(run, step, inputs)

    monkeypatch.setattr(GraphRun, '_call_helper', record)
    process = GraphProcess(inputs=programs.doubled_after_task.get_launch_inputs(value=2))
    restored = None
    try:
        assert isinstance(process._do_step(), Continue)
        persister = AiidaCheckpointPersister()
        persister.save_checkpoint(process)
        assert process._run_state.passed == {}
        assert isinstance(process._do_step(), Continue)
        assert calls == ['double']
        helper = process._run_state.graph.step('double').id
        assert process._run_state.passed == {helper: {'result': 6}}
        first = _called(process.node)['add']
        process.close()

        restored = persister.load_checkpoint(process.pid).decode()
        assert restored._run_state.passed == {}
        restored.execute()
        assert calls == ['double', 'double']
        assert restored.outputs['result'].value == 7
        assert _called(restored.node)['add'].pk == first.pk
        assert _call_labels(restored.node) == ['add', 'add_2', 'add_2']
    finally:
        if restored is not None:
            restored.close()
        process.close()


def returns_node(value: int) -> orm.Int:
    return orm.Int(value)


def returns_node_list(value: int) -> list[orm.Int]:
    return [orm.Int(value)]


def returns_node_union(value: int) -> int | orm.Int:
    return value


def returns_nothing(value: int) -> None:
    return None


def returns_model(value: int) -> AddBundle:
    raise NotImplementedError


def returns_result(value: int) -> Result[int, DivisionErrors]:
    raise NotImplementedError


@pytest.mark.parametrize(
    ('function', 'message'),
    [
        pytest.param(
            returns_node,
            'helper `returns_node` returns the stored node type `Int`, but a helper result is a plain Python value '
            'without a node; return the native value, or drop `helper=True` to store the result as a task output.',
            id='node',
        ),
        pytest.param(
            returns_node_list,
            'helper `returns_node_list` returns the stored node type `Int`, but a helper result is a plain Python '
            'value without a node; return the native value, or drop `helper=True` to store the result as a task '
            'output.',
            id='node-members',
        ),
        pytest.param(
            returns_node_union,
            'helper `returns_node_union` returns the stored node type `Int`, but a helper result is a plain Python '
            'value without a node; return the native value, or drop `helper=True` to store the result as a task '
            'output.',
            id='node-alternative',
        ),
        pytest.param(
            returns_nothing,
            'helper `returns_nothing` must return one plain value; '
            'return named outputs or a `Result` from a task without `helper=True`.',
            id='nothing',
        ),
        pytest.param(
            returns_model,
            'helper `returns_model` must return one plain value; '
            'return named outputs or a `Result` from a task without `helper=True`.',
            id='named-outputs',
        ),
        pytest.param(
            returns_result,
            'helper `returns_result` must return one plain value; '
            'return named outputs or a `Result` from a task without `helper=True`.',
            id='result',
        ),
    ],
)
def test_helper_rejects_return_without_plain_value(function: t.Callable[..., t.Any], message: str) -> None:
    """A helper declaration rejects a return annotation with a stored node type, or without a single value."""
    with pytest.raises(GraphTypeCheckError) as excinfo:
        task(helper=True)(function)
    assert str(excinfo.value) == message


def test_helper_result_cannot_be_graph_output() -> None:
    """A graph cannot return the plain result of a helper, because it has no node."""
    with pytest.raises(GraphTypeCheckError) as excinfo:
        programs.returns_helper_result.build()
    assert str(excinfo.value) == (
        'graph output `result` holds the plain Python result of helper `double`, which has no node; '
        'pass it to a task to store it, or drop `helper=True` from the helper.'
    )


def test_helper_predicate_requires_bool() -> None:
    """A branch predicate from a helper must be a `bool`, as for an expression; a number has no truth test."""
    with pytest.raises(GraphTypeCheckError) as excinfo:
        programs.branch_on_number.build()
    assert str(excinfo.value) == (
        'dependency `double.result` to branch `branch_1` predicate has incompatible types: `int` cannot feed `bool`.'
    )


@pytest.mark.parametrize(
    'process_class',
    [pytest.param(ArithmeticAddCalculation, id='calcjob'), pytest.param(MultiplyAddWorkChain, id='workchain')],
)
def test_helper_rejects_process_class(process_class: t.Any) -> None:
    """Only a task function can be a helper; a process class always runs as a process."""
    with pytest.raises(GraphTypeCheckError) as excinfo:
        task(helper=True)(process_class)
    assert str(excinfo.value) == (
        f'`helper=True` applies to task functions; `{process_class.__name__}` is a process class, '
        'which always runs as a process; drop `helper=True`.'
    )


def test_graph_has_no_helper_option() -> None:
    """A graph runs as a process, so `graph` takes no `helper` option."""
    with pytest.raises(TypeError, match=re.escape("graph() got an unexpected keyword argument 'helper'")):
        graph(helper=True)  # type: ignore[call-overload]


def test_helper_requires_boolean() -> None:
    with pytest.raises(GraphValidationError, match=re.escape('`helper` must be a boolean, not 1.')):
        task(helper=1)  # type: ignore[call-overload]


@pytest.mark.usefixtures('aiida_profile_clean')
def test_runtime_config_rejects_helper() -> None:
    """A helper takes no inputs or metadata at launch, so `runtime_config` cannot address it."""
    with pytest.raises(GraphValidationError) as excinfo:
        run_get_node(programs.doubled, value=2, runtime_config={'double': {'metadata': {'label': 'first'}}})
    assert str(excinfo.value) == (
        'runtime_config placement `double`, input ``: a helper call site runs without a process, '
        'so it takes no inputs or metadata at launch; remove it from `runtime_config`.'
    )
