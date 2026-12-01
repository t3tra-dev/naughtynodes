"""Smoke tests for the native build, Python bindings, and installed typing data."""

from importlib.metadata import distribution
from importlib.resources import files

from naughtynodes._native import AcceptorDraft, AcceptorStorage, Context


def test_installed_package_contains_generated_stub_and_typing_marker() -> None:
    installed = distribution("naughtynodes")
    stub = installed.locate_file("naughtynodes/_native.pyi")
    assert "class RegisterTable:" in stub.read_text()

    # Editable installs keep Python files, including py.typed, in the source tree.
    assert files("naughtynodes").joinpath("py.typed").is_file()


def test_native_snapshot_owns_context_and_transition_records() -> None:
    def construct() -> AcceptorStorage:
        context = Context()
        draft = AcceptorDraft(context, context.new_domain(1))
        state = draft.state()
        draft.set_initial(state)
        draft.transition(state, draft.symbol(0), state)
        return draft.finish()

    storage = construct()
    edge = storage.transitions(0)[0]
    assert storage.state_count == 1
    del storage
    assert edge.source == edge.target == edge.input == 0
