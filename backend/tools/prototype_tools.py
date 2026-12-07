"""Pure Python computation used by the delegation demo."""


def word_count(text: str) -> int:
    """Count whitespace-separated words."""
    return len(text.split())
