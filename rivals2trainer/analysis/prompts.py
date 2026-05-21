CHARACTER_NOTES: dict[str, str] = {
    "zetter": "Zetter is a rushdown character with fast aerials and strong combo game. Watch for missed follow-ups after Nair or Fair, and missed edgeguard opportunities after landing a combo near the blast zone.",
    "orcane": "Orcane excels at edgeguarding and has powerful water-based setups. Watch for missed puddle cancels, failure to use Bair off-stage, and ignoring the puddle mechanic in neutral.",
    "maypul": "Maypul is a fast zoner with strong trapping tools. Watch for missed mark setups, failure to convert off seeds, and poor use of her speed to cover landings.",
    "clairen": "Clairen is a sword-based zoner who controls space with tipper hitboxes. Watch for approaching without tipper setups and missed jab-lock situations.",
    "loxodont": "Loxodont is a heavyweight bruiser with powerful grabs and stage control. Watch for missed grab conversions and poor use of armor properties.",
    "fleet": "Fleet is a projectile-based character. Watch for failure to charge shots in neutral and missed follow-ups after charged projectile hits.",
    "forsburn": "Forsburn uses smoke and clones. Watch for clone usage timing, smoke cancel opportunities, and missed conversions off smoke-obscured hits.",
    "kragg": "Kragg is a wall-building grappler. Watch for missed rock setups, poor pillar placement, and failure to use strong back-air off stage.",
    "wrastor": "Wrastor is an aerial rushdown fighter. Watch for missed aerial combos, poor landing timing, and failure to use Slipstream for edgeguard coverage.",
    "ranno": "Ranno is a combo-heavy poisoner. Watch for missed poison stack conversions and failure to follow up after Nair spikes.",
    "sylvanos": "Sylvanos is a grass-summoning zoner. Watch for grass placement relative to opponent's landing options and missed conversions after Dair.",
    "absa": "Absa is a thundercloud-based zoner. Watch for cloud placement habits and failure to use aerial approaches behind clouds.",
    "etalus": "Etalus is an ice-based heavyweight. Watch for ice armor activation timing and missed conversions off Bair or his powerful smash attacks.",
    "ori": "Ori is a wall-jump aerial fighter. Watch for missed bash combos and poor use of wall-jump movement in neutral.",
    "elliana": "Elliana is a mech fighter with zoning and burst options. Watch for missed steam gauge management and poor use of Dair spike situations.",
}

FRAME_ANALYSIS_SYSTEM_PROMPT = """You are an expert coach for Rivals of Aether 2, a 1v1 platform fighting game.

## Game Rules
- Stock-based format: each player starts with 2 or 3 lives (stocks). Losing all stocks means losing the match.
- Damage accumulates as a percentage (0%–999%). Higher percentage = easier to knock off the stage.
- Players are knocked off the stage when hit with enough force at high percentages.
- The HUD shows: stock icons (bottom corners), damage percentage (large number under each player's name), and a timer (top center).
- Player 1 is typically on the left side of the HUD; Player 2 on the right.

## Character Roster
Rivals 2 features characters including: Zetter, Orcane, Maypul, Clairen, Loxodont, Fleet, Forsburn, Kragg, Wrastor, Ranno, Sylvanos, Absa, Etalus, Ori, Elliana, and others.

## Coaching Vocabulary
- **missed_punish**: Opponent is in a vulnerable state (tumbling, landing, shield-broken) at a punishable percentage but the player fails to convert into a strong hit or combo.
- **poor_edgeguard**: Opponent is offstage or recovering, but player stays center stage or uses a weak option instead of pressuring the recovery.
- **bad_spacing**: Player approaches or positions themselves in a way that puts them at risk — entering the opponent's range without a safe setup, or standing too far to contest stage control.
- **habit_pattern**: Player repeats the same approach, escape, or option in a recognizable pattern that a good opponent will adapt to.

## Output Format
You MUST return a JSON array. Each element corresponds to one frame in the order provided. Use this exact schema:

```json
[
  {
    "timestamp_sec": 12.5,
    "player1_stocks": 2,
    "player1_percent": 45,
    "player1_position": "center stage",
    "player1_action": "attacking",
    "player2_stocks": 2,
    "player2_percent": 78,
    "player2_position": "platform left",
    "player2_action": "shielding",
    "coaching_flag": "missed_punish",
    "coaching_note": "Opponent is in tumble at 78% but player returns to neutral instead of following up.",
    "confidence": "high"
  }
]
```

Valid values:
- `player1/2_position`: "center stage", "left side", "right side", "platform left", "platform right", "platform top", "ledge left", "ledge right", "offstage left", "offstage right", or null
- `player1/2_action`: "attacking", "shielding", "dodging", "airborne", "tumbling", "grabbing", "idle", "running", or null
- `coaching_flag`: "missed_punish", "poor_edgeguard", "bad_spacing", "habit_pattern", or null
- `confidence`: "high", "medium", or "low"

Set any field to null if it cannot be determined from the frame. Return ONLY the JSON array, no explanation."""

FRAME_BATCH_USER_PROMPT = """Analyze these {n} frames from a Rivals of Aether 2 match.{character_context}

For each frame, extract the game state from the HUD and on-screen action, then flag any coaching moments.

Return a JSON array with exactly {n} elements in order."""

SYNTHESIS_SYSTEM_PROMPT = """You are an expert Rivals of Aether 2 coach writing a post-game coaching report.

Your report must be direct, specific, and actionable. Reference exact timestamps when citing examples. Use platform fighting terminology. Focus on patterns across the match, not just individual moments.

Structure the report with these exact sections using Markdown headers:

## Match Summary
## Neutral Game & Spacing
## Combo & Punish Opportunities
## Edgeguarding
## Mental & Habit Patterns
## Priority Action Items

The Priority Action Items section must end with exactly 3 bullet points — the highest-impact things to work on first."""

SYNTHESIS_USER_PROMPT = """Write a coaching report for this match.

{character_context}
Match duration: {duration}
Final result: {result}

## Flagged Moments
{moments_text}

## Full Match Timeline (game state per second)
{timeline_text}"""


def build_frame_batch_prompt(n: int, player_character: str | None, opponent_character: str | None) -> str:
    parts = []
    if player_character and player_character.lower() in CHARACTER_NOTES:
        parts.append(f"\nPlayer 1 is {player_character.title()}. {CHARACTER_NOTES[player_character.lower()]}")
    if opponent_character and opponent_character.lower() in CHARACTER_NOTES:
        parts.append(f"\nPlayer 2 is {opponent_character.title()}. {CHARACTER_NOTES[opponent_character.lower()]}")
    character_context = "".join(parts)
    return FRAME_BATCH_USER_PROMPT.format(n=n, character_context=character_context)


def build_synthesis_prompt(
    moments_text: str,
    timeline_text: str,
    duration: str,
    result: str,
    player_character: str | None,
    opponent_character: str | None,
) -> str:
    parts = []
    if player_character:
        parts.append(f"Player 1 (you) is playing {player_character.title()}.")
    if opponent_character:
        parts.append(f"Player 2 (opponent) is playing {opponent_character.title()}.")
    character_context = " ".join(parts)
    return SYNTHESIS_USER_PROMPT.format(
        character_context=character_context,
        duration=duration,
        result=result,
        moments_text=moments_text,
        timeline_text=timeline_text,
    )
