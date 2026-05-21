from dataclasses import dataclass

import anthropic

from rivals2trainer.analysis.frame_analyzer import FrameObservation
from rivals2trainer.analysis.prompts import (
    SYNTHESIS_SYSTEM_PROMPT,
    build_synthesis_prompt,
)

SYNTHESIS_MODEL_DEFAULT = "claude-sonnet-4-6"
SYNTHESIS_MODEL_HQ = "claude-opus-4-7"


@dataclass
class CoachingMoment:
    timestamp_sec: float
    flag: str
    note: str
    confidence: str


def detect_moments(observations: list[FrameObservation]) -> list[CoachingMoment]:
    moments: list[CoachingMoment] = []
    flag_counts: dict[str, int] = {}

    for i, obs in enumerate(observations):
        if obs.coaching_flag and obs.coaching_flag != "null":
            moments.append(CoachingMoment(
                timestamp_sec=obs.timestamp_sec,
                flag=obs.coaching_flag,
                note=obs.coaching_note or "",
                confidence=obs.confidence,
            ))
            flag_counts[obs.coaching_flag] = flag_counts.get(obs.coaching_flag, 0) + 1

        # Missed punish: opponent tumbling at high %, player returns to neutral
        if (
            obs.player2_action == "tumbling"
            and obs.player2_percent is not None
            and obs.player2_percent >= 60
            and obs.player1_action == "idle"
            and not any(m.timestamp_sec == obs.timestamp_sec for m in moments)
        ):
            moments.append(CoachingMoment(
                timestamp_sec=obs.timestamp_sec,
                flag="missed_punish",
                note=f"Opponent tumbling at {obs.player2_percent}% but player is idle — potential punish window missed.",
                confidence="medium",
            ))

        # Poor edgeguard: player center stage while opponent offstage
        if (
            obs.player2_position and "offstage" in obs.player2_position
            and obs.player1_position == "center stage"
            and obs.player2_stocks is not None
            and obs.player2_stocks > 0
            and not any(m.timestamp_sec == obs.timestamp_sec for m in moments)
        ):
            moments.append(CoachingMoment(
                timestamp_sec=obs.timestamp_sec,
                flag="poor_edgeguard",
                note="Opponent offstage but player staying center stage — edgeguard opportunity missed.",
                confidence="medium",
            ))

    return sorted(moments, key=lambda m: m.timestamp_sec)


def _format_timestamp(sec: float) -> str:
    m = int(sec) // 60
    s = int(sec) % 60
    return f"{m}:{s:02d}"


def _infer_result(observations: list[FrameObservation]) -> str:
    last = next((o for o in reversed(observations) if o.player1_stocks is not None), None)
    if not last:
        return "Unknown"
    if last.player1_stocks == 0:
        return "Player 1 lost"
    if last.player2_stocks == 0:
        return "Player 1 won"
    return "Match did not complete"


def build_report(
    client: anthropic.Anthropic,
    observations: list[FrameObservation],
    moments: list[CoachingMoment],
    player_character: str | None,
    opponent_character: str | None,
    high_quality: bool = False,
) -> str:
    model = SYNTHESIS_MODEL_HQ if high_quality else SYNTHESIS_MODEL_DEFAULT

    duration_sec = observations[-1].timestamp_sec if observations else 0
    duration = _format_timestamp(duration_sec)
    result = _infer_result(observations)

    moments_lines = []
    for m in moments:
        ts = _format_timestamp(m.timestamp_sec)
        moments_lines.append(f"- [{ts}] **{m.flag}** ({m.confidence}): {m.note}")
    moments_text = "\n".join(moments_lines) if moments_lines else "No specific moments flagged."

    timeline_lines = []
    for obs in observations:
        ts = _format_timestamp(obs.timestamp_sec)
        p1 = f"P1 {obs.player1_stocks}st {obs.player1_percent}% {obs.player1_position or '?'}"
        p2 = f"P2 {obs.player2_stocks}st {obs.player2_percent}% {obs.player2_position or '?'}"
        timeline_lines.append(f"[{ts}] {p1} | {p2}")
    timeline_text = "\n".join(timeline_lines[:120])  # cap to avoid huge prompts

    user_prompt = build_synthesis_prompt(
        moments_text=moments_text,
        timeline_text=timeline_text,
        duration=duration,
        result=result,
        player_character=player_character,
        opponent_character=opponent_character,
    )

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=[
            {
                "type": "text",
                "text": SYNTHESIS_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_prompt}],
        betas=["prompt-caching-2024-07-31"],
    )

    return response.content[0].text
