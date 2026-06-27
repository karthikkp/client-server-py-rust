"""CLI entry point for inference engineering experiments."""

import typer

app = typer.Typer(name="ie", help="Inference Engineering CLI")


@app.command()
def hello():
    """Verify the setup works."""
    typer.echo("🚀 Inference Engineering — Python setup OK!")


@app.command()
def info():
    """Show environment info."""
    import torch
    import platform

    typer.echo(f"Python:    {platform.python_version()}")
    typer.echo(f"PyTorch:  {torch.__version__}")
    typer.echo(f"CUDA:     {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        typer.echo(f"GPU:      {torch.cuda.get_device_name(0)}")
        typer.echo(f"VRAM:    {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")


if __name__ == "__main__":
    app()