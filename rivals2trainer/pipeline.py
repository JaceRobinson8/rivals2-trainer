import math
from dataclasses import dataclass

import anthropic
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from rivals2trainer.extraction.frames import extract_frames
from rivals2trainer.analysis.frame_analyzer import analyze_all_frames
from rivals2trainer.synthesis.report_builder import build_report, detect_moments
from rivals2trainer.output.renderer import MatchMetadata, render_report, save_report

console = Console()


@dataclass
class PipelineConfig:
    video_path: str
    player_character: str | None = None
    opponent_character: str | None = None
    sample_fps: float = 1.0
    batch_size: int = 8
    high_quality: bool = False
    save: bool = False
    verbose: bool = False


def _format_duration(sec: float) -> str:
    m = int(sec) // 60
    s = int(sec) % 60
    return f"{m}:{s:02d}"


def run_pipeline(client: anthropic.Anthropic, config: PipelineConfig) -> None:
    import os
    filename = os.path.basename(config.video_path)

    # Stage 1: Extract frames
    console.print(f"[cyan]Extracting frames from[/cyan] [bold]{filename}[/bold]...")
    frames = extract_frames(config.video_path, sample_rate_fps=config.sample_fps)

    if not frames:
        console.print("[red]No frames extracted. Is the video path correct?[/red]")
        return

    duration_sec = frames[-1].timestamp_sec
    duration_str = _format_duration(duration_sec)
    batch_count = math.ceil(len(frames) / config.batch_size)

    console.print(
        f"  [dim]{len(frames)} frames extracted ({duration_str} at {config.sample_fps}fps sampling)[/dim]"
    )

    # Stage 2: Analyze frames
    console.print(f"\n[cyan]Analyzing {len(frames)} frames in {batch_count} batches...[/cyan]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Analyzing frames", total=len(frames))

        def on_batch(n: int) -> None:
            progress.advance(task, n)

        observations = analyze_all_frames(
            client,
            frames,
            batch_size=config.batch_size,
            player_character=config.player_character,
            opponent_character=config.opponent_character,
            on_batch_complete=on_batch,
        )

    flagged = [o for o in observations if o.coaching_flag]
    console.print(f"  [dim]{len(flagged)} coaching moments flagged by Claude[/dim]")

    # Stage 3: Detect moments
    moments = detect_moments(observations)
    if config.verbose:
        console.print(f"  [dim]{len(moments)} total moments after pattern detection[/dim]")

    # Stage 4: Synthesize report
    model_label = "claude-opus-4-7" if config.high_quality else "claude-sonnet-4-6"
    console.print(f"\n[cyan]Synthesizing coaching report with[/cyan] [bold]{model_label}[/bold]...")

    report_text = build_report(
        client,
        observations,
        moments,
        player_character=config.player_character,
        opponent_character=config.opponent_character,
        high_quality=config.high_quality,
    )

    # Stage 5: Render
    console.print()
    metadata = MatchMetadata(
        video_filename=filename,
        duration_str=duration_str,
        frame_count=len(frames),
        batch_count=batch_count,
    )
    render_report(report_text, metadata)

    if config.save:
        out_path = save_report(report_text, config.video_path)
        console.print(f"\n[green]Report saved to:[/green] {out_path}")
