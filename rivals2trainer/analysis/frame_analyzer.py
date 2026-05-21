import json
from dataclasses import dataclass

import anthropic

from rivals2trainer.extraction.frames import FrameData
from rivals2trainer.analysis.prompts import (
    FRAME_ANALYSIS_SYSTEM_PROMPT,
    build_frame_batch_prompt,
)

ANALYSIS_MODEL = "claude-sonnet-4-6"


@dataclass
class FrameObservation:
    timestamp_sec: float
    player1_stocks: int | None
    player1_percent: int | None
    player1_position: str | None
    player1_action: str | None
    player2_stocks: int | None
    player2_percent: int | None
    player2_position: str | None
    player2_action: str | None
    coaching_flag: str | None
    coaching_note: str | None
    confidence: str


def _parse_observations(raw: str, frames: list[FrameData]) -> list[FrameObservation]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        raw = raw.rsplit("```", 1)[0]

    data = json.loads(raw)
    observations = []
    for i, item in enumerate(data):
        ts = item.get("timestamp_sec", frames[i].timestamp_sec if i < len(frames) else 0.0)
        observations.append(FrameObservation(
            timestamp_sec=float(ts),
            player1_stocks=item.get("player1_stocks"),
            player1_percent=item.get("player1_percent"),
            player1_position=item.get("player1_position"),
            player1_action=item.get("player1_action"),
            player2_stocks=item.get("player2_stocks"),
            player2_percent=item.get("player2_percent"),
            player2_position=item.get("player2_position"),
            player2_action=item.get("player2_action"),
            coaching_flag=item.get("coaching_flag"),
            coaching_note=item.get("coaching_note"),
            confidence=item.get("confidence", "low"),
        ))
    return observations


def analyze_batch(
    client: anthropic.Anthropic,
    frames: list[FrameData],
    previous_context: str,
    player_character: str | None,
    opponent_character: str | None,
) -> tuple[list[FrameObservation], str]:
    user_prompt = build_frame_batch_prompt(len(frames), player_character, opponent_character)

    content: list[dict] = []
    if previous_context:
        content.append({"type": "text", "text": f"Previous match state: {previous_context}\n\n"})

    for frame in frames:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": frame.image_media_type,
                "data": frame.image_b64,
            },
        })

    content.append({"type": "text", "text": user_prompt})

    response = client.messages.create(
        model=ANALYSIS_MODEL,
        max_tokens=4096,
        system=[
            {
                "type": "text",
                "text": FRAME_ANALYSIS_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": content}],
        betas=["prompt-caching-2024-07-31"],
    )

    raw = response.content[0].text
    try:
        observations = _parse_observations(raw, frames)
    except (json.JSONDecodeError, IndexError, KeyError):
        # Ask Claude to fix malformed JSON
        fix_response = client.messages.create(
            model=ANALYSIS_MODEL,
            max_tokens=4096,
            messages=[
                {"role": "user", "content": content},
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Your response was not valid JSON. Please return only the JSON array, nothing else."},
            ],
        )
        observations = _parse_observations(fix_response.content[0].text, frames)

    last = observations[-1] if observations else None
    if last:
        context = (
            f"t={last.timestamp_sec:.1f}s — "
            f"P1: {last.player1_stocks} stocks {last.player1_percent}% {last.player1_position or 'unknown position'}, "
            f"P2: {last.player2_stocks} stocks {last.player2_percent}% {last.player2_position or 'unknown position'}"
        )
    else:
        context = previous_context

    return observations, context


def analyze_all_frames(
    client: anthropic.Anthropic,
    all_frames: list[FrameData],
    batch_size: int = 8,
    player_character: str | None = None,
    opponent_character: str | None = None,
    on_batch_complete: callable | None = None,
) -> list[FrameObservation]:
    all_observations: list[FrameObservation] = []
    previous_context = ""

    for i in range(0, len(all_frames), batch_size):
        batch = all_frames[i : i + batch_size]
        observations, previous_context = analyze_batch(
            client, batch, previous_context, player_character, opponent_character
        )
        all_observations.extend(observations)
        if on_batch_complete:
            on_batch_complete(len(batch))

    return all_observations
