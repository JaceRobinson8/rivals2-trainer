import os
import pathlib
from dataclasses import dataclass

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()


@dataclass
class MatchMetadata:
    video_filename: str
    duration_str: str
    frame_count: int
    batch_count: int


def render_report(report_text: str, metadata: MatchMetadata) -> None:
    subtitle = (
        f"[dim]{metadata.video_filename} | {metadata.duration_str} | "
        f"{metadata.frame_count} frames analyzed[/dim]"
    )
    console.print(
        Panel(
            Markdown(report_text),
            title="[bold cyan]Rivals 2 Coaching Report[/bold cyan]",
            subtitle=subtitle,
            border_style="cyan",
            padding=(1, 2),
        )
    )


def save_report(report_text: str, video_path: str) -> str:
    base = pathlib.Path(video_path).stem
    out_path = str(pathlib.Path(video_path).parent / f"{base}_coaching_report.md")
    with open(out_path, "w") as f:
        f.write(report_text)
    return out_path
