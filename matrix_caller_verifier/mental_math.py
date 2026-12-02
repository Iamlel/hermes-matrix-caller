"""Mental-math challenge verifier: the former controller ``_authenticate`` loop, expressed over ``VerifyContext``.

The controller has already played the generic announcement. Each round speaks the single outstanding challenge
from local digit clips, listens through core's local digit recognizer, and submits the heard text to the
call-bound ``AuthSession``. Only the outcome is logged, never digits, inputs or answers.
"""

from __future__ import annotations

import functools
import logging

from matrix_caller.verifier import Grant, VerifyContext

from .auth import AuthEngine
from .numeric_stt import normalize_digits

logger = logging.getLogger(__name__)

__all__ = ["MentalMathVerifier"]


class MentalMathVerifier:
    name = "mental_math"

    def __init__(self, engine: AuthEngine) -> None:
        self._engine = engine
        self._demo = bool(getattr(engine, "demo", False))

    def __repr__(self) -> str:
        return f"MentalMathVerifier(demo={self._demo}, inputs={list(self._engine.spec.inputs)}, rule=<redacted>)"

    @property
    def demo(self) -> bool:
        return self._demo

    @property
    def allow_oh(self) -> bool:
        return self._engine.policy.allow_oh

    async def verify(self, ctx: VerifyContext) -> Grant | None:
        engine = self._engine
        session = engine.new_session(ctx.call_id, ctx.connection_id, now=ctx.clock())
        normalize = functools.partial(normalize_digits, allow_oh=engine.policy.allow_oh)
        expected_digits = engine.spec.answer_digits[1]
        challenge = None
        fresh = True
        try:
            while not ctx.stopped():
                if fresh or challenge is None:
                    try:
                        challenge = session.challenge(now=ctx.clock())
                    except RuntimeError:
                        return None
                await ctx.play_digits([challenge.inputs[name] for name in engine.spec.inputs])
                heard = await ctx.listen_digits(challenge.expires_at, expected_digits, normalize)
                if ctx.stopped():
                    return None
                result = session.submit(heard or "", call_id=ctx.call_id, connection_id=ctx.connection_id,
                                        now=ctx.clock())
                logger.info("rtc_auth stage=submit outcome=%s", result.outcome)
                if result.outcome == "granted" and result.grant is not None:
                    await ctx.play_clip("verified")
                    return result.grant
                if result.outcome == "failed":
                    return None
                fresh = result.outcome == "retry"
                await ctx.play_clip("retry" if fresh else "sorry")
            return None
        finally:
            session.abort()
