"""Test-only secret routes for controller planning fixtures (no production code, no real secrets, no network).

The controller resolves the caller-check rule through Hermes's public ``agent.secret_scope.get_secret`` whenever
Hermes is importable, and from its explicitly supplied environment only when Hermes is genuinely absent. A planning
fixture that hands its synthetic rule over as a plain mapping therefore depends on whether the host running the tests
has Hermes installed. ``secret_route`` makes that explicit and runs each opted-in test under both routes:

* ``hermes``: a Hermes host. ``service.hermes_secret_getter`` returns a name-scoped stand-in for ``get_secret`` that
  answers only the explicit synthetic test secrets (any other name is a miss) and records every request; the explicit
  controller environment handed to ``plan_service`` is empty, so the rule can only have come through the helper.
* ``standalone``: Hermes's ``agent`` package is genuinely not importable (blocked in ``sys.modules``), so the
  controller's real probe reports absence and the synthetic secrets are its explicitly supplied environment.

Opt-in only (never autouse) and applied only inside ``with route.secrets(...)`` around the planning call, so the
explicit negative secret-boundary tests elsewhere keep their own Hermes/standalone setup and are never masked.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator, Mapping

import pytest

from matrix_caller import service

ROUTES = ("hermes", "standalone")


class SecretRoute:
    def __init__(self, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
        assert kind in ROUTES, kind
        self.kind = kind
        self._monkeypatch = monkeypatch
        #: Names requested from the scoped Hermes stand-in (``hermes`` route only).
        self.requested: list[str] = []

    def __repr__(self) -> str:
        return f"SecretRoute({self.kind})"

    @contextlib.contextmanager
    def secrets(self, secrets: Mapping[str, str]) -> Iterator[dict[str, str]]:
        """Within the block the explicit test-only ``secrets`` are reachable only through this route; yields the
        explicit controller environment to pass to ``plan_service``."""
        scoped = dict(secrets)
        with self._monkeypatch.context() as patch:
            if self.kind == "hermes":
                def get_secret(name: str, default: str | None = None) -> str | None:
                    self.requested.append(name)
                    return scoped.get(name, default)

                patch.setattr(service, "hermes_secret_getter", lambda: get_secret)
                yield {}
            else:
                patch.setitem(sys.modules, "agent", None)
                patch.setitem(sys.modules, "agent.secret_scope", None)
                yield dict(scoped)


@pytest.fixture(params=ROUTES)
def secret_route(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> SecretRoute:
    return SecretRoute(request.param, monkeypatch)
