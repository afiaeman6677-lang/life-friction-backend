"""Reply providers. `LLMProvider` calls any OpenAI-compatible chat API (SI-3); `ScriptedProvider`
is the fallback used when no API key is configured (AD-4: "fallback static messages")."""

import logging
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.coach.knowledge import Technique
from app.core.config import settings
from app.domain.enums import ChatMode

log = logging.getLogger("app.coach")


class CoachUnavailable(Exception):
    pass


@dataclass(frozen=True)
class CoachContext:
    """Pseudonymous behavioral context sent with a message. No name, email or ids (NFR-PR1)."""

    friction: str | None
    productivity: str | None
    focus: str | None
    consistency: int | None
    resistency: int | None
    procrastination_risk: str | None
    sleep_avg_7day: float | None
    goals: list[str]

    def as_text(self) -> str:
        parts = [
            f"friction type today: {self.friction or 'unknown'}",
            f"predicted productivity: {self.productivity or 'unknown'}",
            f"predicted focus: {self.focus or 'unknown'}",
            f"consistency score: {self.consistency if self.consistency is not None else 'unknown'}/100",
            f"procrastination risk: {self.procrastination_risk or 'unknown'}",
        ]
        if self.sleep_avg_7day is not None:
            parts.append(f"average sleep this week: {self.sleep_avg_7day:g} hours")
        if self.goals:
            parts.append("student's goals: " + "; ".join(self.goals))
        return "\n".join(f"- {p}" for p in parts)


SYSTEM_PROMPT = """You are the LifeFriction AI Coach, a supportive behavioral coach for university students.
Rules:
- You are NOT a therapist, psychologist or doctor. Never diagnose, never give medical or medication advice.
- Be warm, brief (under 120 words) and non-judgemental. "Focus on progress, not perfection."
- Use the student's context and, when useful, ONE of the approved techniques provided. Do not invent other techniques.
- Never ask for or mention personal identifying details.
{mode_rule}"""
VENT_RULE = (
    "- Vent Mode: listen first, reflect and validate feelings, then ask one gentle question. Advice only if asked."
)
COACH_RULE = "- Coach Mode: give one concrete, small next step the student can do today."


class Provider(Protocol):
    def reply(
        self,
        message: str,
        history: list[tuple[str, str]],
        ctx: CoachContext,
        techniques: list[Technique],
        mode: ChatMode,
        emotion: str,
    ) -> str: ...


class LLMProvider:
    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client

    def reply(
        self,
        message: str,
        history: list[tuple[str, str]],
        ctx: CoachContext,
        techniques: list[Technique],
        mode: ChatMode,
        emotion: str,
    ) -> str:
        system = SYSTEM_PROMPT.format(mode_rule=VENT_RULE if mode == ChatMode.VENT else COACH_RULE)
        system += "\n\nStudent context:\n" + ctx.as_text()
        system += f"\nDetected tone of the latest message: {emotion}"
        system += "\n\nApproved techniques:\n" + "\n".join(f"- {t.title}: {t.text}" for t in techniques)
        messages = [{"role": "system", "content": system}]
        messages += [{"role": "user" if s == "user" else "assistant", "content": t} for s, t in history]
        messages.append({"role": "user", "content": message})
        payload = {"model": settings.llm_model, "messages": messages, "max_tokens": 300, "temperature": 0.7}
        headers = {"Authorization": f"Bearer {settings.llm_api_key}"}
        url = settings.llm_base_url.rstrip("/") + "/chat/completions"

        client = self._client or httpx.Client(timeout=settings.llm_timeout_seconds)
        try:
            for attempt in range(2):  # SD-10: one retry
                try:
                    r = client.post(url, json=payload, headers=headers)
                    if r.status_code >= 500 or r.status_code == 429:
                        raise httpx.HTTPStatusError("upstream", request=r.request, response=r)
                    r.raise_for_status()
                    text = (r.json()["choices"][0]["message"]["content"] or "").strip()
                    if not text:
                        raise CoachUnavailable("empty reply")
                    return text
                except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
                    log.warning("llm_call_failed attempt=%d error=%s", attempt + 1, type(e).__name__)
                except (KeyError, IndexError, ValueError) as e:
                    log.warning("llm_bad_response error=%s", type(e).__name__)
                    break
            raise CoachUnavailable("llm unavailable")
        finally:
            if self._client is None:
                client.close()


class ScriptedProvider:
    """Deterministic, context-aware replies (port of the frontend demo coach)."""

    def reply(
        self,
        message: str,
        history: list[tuple[str, str]],
        ctx: CoachContext,
        techniques: list[Technique],
        mode: ChatMode,
        emotion: str,
    ) -> str:
        tip = techniques[0] if techniques else None
        tip_text = f" One thing that often helps: {tip.title.lower()}. {tip.text}" if tip else ""
        friction = (ctx.friction or "a demanding day").lower()
        if emotion in ("stressed", "overwhelmed"):
            return (
                f"That sounds really heavy, and it makes sense you feel that way. Your check-in points to "
                f"{friction}.{tip_text} Then write down only the ONE task that matters most today."
            )
        if emotion == "burnt out":
            sleep = f" Your sleep has averaged {ctx.sleep_avg_7day:g} hrs this week." if ctx.sleep_avg_7day else ""
            return f"You sound drained, and that's okay to admit.{sleep}{tip_text} Small shifts compound."
        if emotion == "unmotivated":
            return (
                "Low motivation isn't a character flaw, it's a signal. You're here now, and that counts."
                f"{tip_text} If you want to stop after that, you can. Deal?"
            )
        if emotion == "confused":
            return f"Feeling stuck is normal when a task is unclear.{tip_text}"
        if emotion == "positive":
            return "That's great to hear! What helped today? Noticing it makes it easier to repeat."
        if mode == ChatMode.VENT:
            return "I'm here and I'm listening. Take your time. What's been weighing on you the most today?"
        consistency = f"Your Consistency Score is {ctx.consistency}/100. " if ctx.consistency is not None else ""
        return f"Thanks for sharing. {consistency}Ask me about focus, sleep, motivation or your scores.{tip_text}"


def get_provider() -> Provider:
    return LLMProvider() if settings.llm_api_key else ScriptedProvider()
