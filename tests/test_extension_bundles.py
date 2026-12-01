"""Whole dependency closures are checked before a fresh host is configured."""

import pytest

from naughtynodes.extensions import Export, Extension, Extensions, Registration
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation


def key(name: str) -> DefinitionKey:
    return DefinitionKey("tests.extensions", name)


def test_registration_manifest_is_checked_against_the_actual_host() -> None:
    registration = Registration[list[str]](
        Export("pass", key("one")), lambda h, _e: h.append("one"), lambda h, _e: h == ["one"]
    )
    extension = Extension[list[str]].from_registrations(key("bundle"), (), (registration,))
    extensions = Extensions[list[str]]()
    extensions.register(extension)
    assert extensions.build((key("bundle"),), list[str], Evaluation()).host == ["one"]
    absent = Registration[list[str]](Export("pass", key("missing")), lambda _h, _e: None, lambda h, _e: "missing" in h)
    extensions.register(Extension[list[str]].from_registrations(key("invalid"), (), (absent,)))
    with pytest.raises(ContractError, match="did not publish"):
        extensions.build((key("invalid"),), list[str], Evaluation())


def bundle(name: str, dependencies: tuple[str, ...] = (), exports: tuple[Export, ...] = ()) -> Extension[list[str]]:
    def verify(host: list[str], _e: Evaluation) -> None:
        if name not in host:
            raise ContractError("Missing extension contribution.")

    return Extension(
        key(name), tuple(key(d) for d in dependencies), exports, lambda host, _e: host.append(name), verify
    )


def test_dependency_diamonds_install_once_in_a_fresh_host() -> None:
    extensions = Extensions[list[str]]()
    for extension in (
        bundle("base"),
        bundle("left", ("base",)),
        bundle("right", ("base",)),
        bundle("root", ("left", "right")),
    ):
        extensions.register(extension)
    first = extensions.build((key("root"),), list[str], Evaluation())
    second = extensions.build((key("root"), key("left")), list[str], Evaluation())
    assert first.host == second.host == ["base", "left", "right", "root"]
    assert first.host is not second.host
    assert first.extensions == tuple(key(name) for name in first.host)


@pytest.mark.parametrize("failure", ("missing", "cycle", "conflict"))
def test_preflight_rejects_invalid_closures_without_constructing_a_host(failure: str) -> None:
    extensions = Extensions[list[str]]()
    export = Export("op", key("shared"))
    if failure == "missing":
        extensions.register(bundle("root", ("absent",)))
    elif failure == "cycle":
        extensions.register(bundle("root", ("base",)))
        extensions.register(bundle("base", ("root",)))
    else:
        extensions.register(bundle("base", exports=(export,)))
        extensions.register(bundle("root", ("base",), (export,)))
    created: list[bool] = []

    def factory() -> list[str]:
        created.append(True)
        return []

    with pytest.raises((ContractError, MissingImplementation)):
        extensions.build((key("root"),), factory, Evaluation())
    assert created == []


def test_final_verification_detects_later_interference_and_discards_failed_host() -> None:
    extensions = Extensions[list[str]]()
    extensions.register(bundle("base"))
    extensions.register(Extension(key("bad"), (key("base"),), (), lambda host, _e: host.clear(), lambda _h, _e: None))
    discarded: list[list[str]] = []
    with pytest.raises(ContractError, match="Missing extension"):
        extensions.build((key("bad"),), list[str], Evaluation(), discard=discarded.append)
    assert discarded == [[]]
    with pytest.raises(ContractError, match="already registered"):
        extensions.register(bundle("base"))


def test_registration_kinds_can_share_a_definition_without_conflict() -> None:
    extensions = Extensions[list[str]]()
    extensions.register(bundle("base", exports=(Export("property", key("x")),)))
    extensions.register(bundle("root", ("base",), (Export("checker", key("x")),)))
    installed = extensions.build((key("root"),), list[str], Evaluation())
    assert len(installed.exports) == 2


def test_discard_failure_retains_the_original_error_and_cleanup_classification() -> None:
    extensions = Extensions[list[str]]()

    def fail(_host: list[str], _evaluation: Evaluation) -> None:
        raise ContractError("Original verification failure.")

    def discard(_host: list[str]) -> None:
        raise RuntimeError("Discard failure.")

    extensions.register(Extension(key("bad"), (), (), lambda _h, _e: None, fail))
    with pytest.raises(ContractError, match="Original verification") as caught:
        extensions.build((key("bad"),), list[str], Evaluation(), discard=discard)
    assert caught.value.diagnostic.cleanup_failed
