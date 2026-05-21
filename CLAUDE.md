# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
uv sync                        # install dependencies
cp .env.example .env           # then add your ANTHROPIC_API_KEY
```

## Running

```bash
python train.py analyze match.mp4
python train.py analyze match.mp4 --character zetter --opponent orcane
python train.py analyze match.mp4 --high-quality --save   # Opus synthesis + save .md report
python train.py analyze match.mp4 --fps 0.5               # cheaper/faster (fewer frames)
```

## Architecture

Five-stage pipeline: **frame extraction → batch vision analysis → pattern detection → report synthesis → terminal rendering**

```
video file
  → rivals2trainer/extraction/frames.py       (OpenCV, 1fps sampling, JPEG 1280px)
  → rivals2trainer/analysis/frame_analyzer.py (Claude vision, batches of 8 frames)
  → rivals2trainer/synthesis/report_builder.py (pure Python moment detection, then one Claude synthesis call)
  → rivals2trainer/output/renderer.py          (Rich terminal output)
```

Orchestrated by `rivals2trainer/pipeline.py`. CLI entry via `rivals2trainer/cli.py` → `train.py`.

## Key Design Decisions

- **Prompt caching**: the frame-analysis system prompt and synthesis system prompt both use `cache_control: ephemeral`, reducing cost ~90% on calls 2-N for a match.
- **Batch size 8**: quality degrades past ~10 images per call for structured JSON extraction tasks.
- **Cross-batch context**: a short text summary of the last frame's game state is passed into each subsequent batch — no extra API call.
- **Two-model strategy**: `claude-sonnet-4-6` for all frame analysis (38 calls); `claude-sonnet-4-6` or `claude-opus-4-7` (with `--high-quality`) only for the final synthesis call.
- **`CHARACTER_NOTES`** in `rivals2trainer/analysis/prompts.py`: character-specific coaching tips injected into the system prompt when `--character` / `--opponent` flags are used.

## Cost

~$0.40–0.60 per 5-minute match at `claude-sonnet-4-6` pricing with prompt caching.
