import importlib

import pytest

torch = pytest.importorskip("torch")
TemporalMemoryCore = importlib.import_module("worker.temporal_memory_core").TemporalMemoryCore


def _make_core() -> TemporalMemoryCore:
    torch.manual_seed(7)
    return TemporalMemoryCore(
        input_dim=12,
        drive_dim=6,
        model_dim=16,
        stm_slots=4,
        ltm_slots=6,
        num_heads=4,
        memory_layers=2,
        dropout=0.0,
    )


def _state_values(state):
    return (state.active, state.short_term, state.long_term, state.elapsed)


def test_state_shapes_and_observation_update():
    core = _make_core()
    state = core.initialize_state(batch_size=3)
    assert tuple(state.active.shape) == (3, 16)
    assert tuple(state.short_term.shape) == (3, 4, 16)
    assert tuple(state.long_term.shape) == (3, 6, 16)
    assert tuple(state.elapsed.shape) == (3, 1)

    observation = torch.randn(3, 12)
    updated = core.advance_observation(state, observation, delta_t=0.25)
    assert updated.elapsed.shape == (3, 1)
    assert torch.allclose(updated.elapsed, torch.full((3, 1), 0.25))
    assert not torch.allclose(updated.active, state.active)
    assert not torch.allclose(updated.short_term, state.short_term)


def test_internal_update_works_without_observation_and_uses_previous_state():
    core = _make_core().eval()
    state = core.initialize_state(batch_size=2)
    state = core.advance_observation(state, torch.randn(2, 12))
    previous = tuple(value.clone() for value in _state_values(state))
    internal_drive = torch.randn(2, 6)

    updated = core.advance_internal(state, internal_drive=internal_drive, delta_t=0.5)

    assert not torch.allclose(updated.active, previous[0])
    assert not torch.allclose(updated.short_term, previous[1])
    assert torch.allclose(updated.elapsed, previous[3] + 0.5)
    # The operation is functional: the caller's previous checkpoint is unchanged.
    for actual, expected in zip(_state_values(state), previous, strict=True):
        assert torch.equal(actual, expected)


def test_internal_update_depends_on_internal_signal_and_elapsed_time():
    core = _make_core().eval()
    state = core.initialize_state()
    state = core.advance_observation(state, torch.randn(1, 12))

    drive_a = torch.zeros(1, 6)
    drive_b = torch.ones(1, 6)
    state_a = core.advance_internal(state, drive_a, delta_t=0.1)
    state_b = core.advance_internal(state, drive_b, delta_t=0.1)
    state_c = core.advance_internal(state, drive_a, delta_t=1.0)

    assert not torch.allclose(state_a.active, state_b.active)
    assert not torch.allclose(state_a.active, state_c.active)


def test_default_internal_drive_allows_no_external_input_argument():
    core = _make_core().eval()
    state = core.initialize_state()
    updated = core.advance_internal(state, delta_t=0.75)
    assert not torch.allclose(updated.active, state.active)
    assert torch.allclose(updated.elapsed, torch.tensor([[0.75]]))


def test_checkpoint_restore_is_exact_and_versioned():
    core = _make_core().eval()
    state = core.initialize_state(batch_size=2)
    state = core.advance_observation(state, torch.randn(2, 12))
    state = core.advance_internal(state, torch.randn(2, 6), delta_t=0.2)

    restored = core.restore_state(state.detached_checkpoint())
    for actual, expected in zip(_state_values(restored), _state_values(state), strict=True):
        assert torch.equal(actual, expected)

    checkpoint = state.detached_checkpoint()
    checkpoint["format_version"] = 999
    with pytest.raises(ValueError, match="format_version"):
        core.restore_state(checkpoint)


def test_context_readout_uses_shared_memory_and_accepts_query():
    core = _make_core().eval()
    state = core.initialize_state(batch_size=2)
    state = core.advance_observation(state, torch.randn(2, 12))
    context_default = core.read_context(state)
    context_query = core.read_context(state, torch.randn(2, 16))
    assert context_default.shape == (2, 16)
    assert context_query.shape == (2, 16)
    assert not torch.allclose(context_default, context_query)


def test_gradients_flow_through_memory_and_temporal_transition():
    core = _make_core().train()
    state = core.initialize_state(batch_size=2)
    state = core.advance_observation(state, torch.randn(2, 12))
    state = core.advance_internal(state, torch.randn(2, 6), delta_t=0.3)
    loss = (
        state.active.square().mean()
        + state.short_term.square().mean()
        + state.long_term.square().mean()
        + core.read_context(state).square().mean()
    )
    loss.backward()

    required = (
        core.observation_projection.weight,
        core.drive_projection.weight,
        core.memory_blocks[0].attention.in_proj_weight,
        core.transition_candidate[0].weight,
        core.transition_time_constant.weight,
    )
    for parameter in required:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad).item() > 0


def test_invalid_delta_t_and_shapes_are_rejected():
    core = _make_core()
    state = core.initialize_state()
    with pytest.raises(ValueError, match="strictly positive"):
        core.advance_internal(state, delta_t=0.0)
    with pytest.raises(ValueError, match="delta_t"):
        core.advance_internal(state, delta_t=torch.ones(3))
    with pytest.raises(ValueError, match="internal_drive"):
        core.advance_internal(state, internal_drive=torch.ones(1, 7))


def test_checkpoint_cannot_be_restored_into_incompatible_core():
    core_a = _make_core()
    core_b = TemporalMemoryCore(
        input_dim=12, drive_dim=6, model_dim=16, stm_slots=5, ltm_slots=6, num_heads=4
    )
    checkpoint = core_a.initialize_state().detached_checkpoint()
    with pytest.raises(ValueError, match="does not match"):
        core_b.restore_state(checkpoint)


def test_state_dtype_must_match_module_parameters():
    core = _make_core()
    with pytest.raises(ValueError, match="dtype must match"):
        core.initialize_state(dtype=torch.float16)


def test_state_device_must_match_module_parameters():
    core = _make_core()
    with pytest.raises(ValueError, match="device must match"):
        core.initialize_state(device="meta")
