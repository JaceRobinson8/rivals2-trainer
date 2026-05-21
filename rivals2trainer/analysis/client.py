import os

import anthropic
from dotenv import load_dotenv

load_dotenv()


def make_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key.")
    return anthropic.Anthropic(api_key=api_key)
