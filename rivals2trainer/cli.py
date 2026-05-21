import click

from rivals2trainer.analysis.client import make_client
from rivals2trainer.pipeline import PipelineConfig, run_pipeline


@click.group()
def main():
    """rivals2-trainer: AI coaching for Rivals of Aether 2."""


@main.command()
@click.argument("video_path", type=click.Path(exists=True))
@click.option("--character", "-c", default=None, help="Your character name (e.g. zetter)")
@click.option("--opponent", "-o", default=None, help="Opponent character name")
@click.option("--fps", default=1.0, show_default=True, type=float, help="Frames per second to sample from video")
@click.option("--batch-size", default=8, show_default=True, type=int, help="Frames per API call")
@click.option("--high-quality", is_flag=True, help="Use claude-opus-4-7 for the final report synthesis")
@click.option("--save", is_flag=True, help="Save report as a Markdown file alongside the video")
@click.option("--verbose", "-v", is_flag=True, help="Show extra details during analysis")
def analyze(video_path, character, opponent, fps, batch_size, high_quality, save, verbose):
    """Analyze a match recording and generate a coaching report."""
    client = make_client()
    config = PipelineConfig(
        video_path=video_path,
        player_character=character,
        opponent_character=opponent,
        sample_fps=fps,
        batch_size=batch_size,
        high_quality=high_quality,
        save=save,
        verbose=verbose,
    )
    run_pipeline(client, config)
