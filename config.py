"""Shared settings for all three projects."""
import os
from dotenv import load_dotenv

load_dotenv()
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
