"""Turn the word weights from LIME into a highlighted post for the app.

    from highlight import clear_weights, highlight_html

    weights = clear_weights(explain(text))         # without the words that hardly matter
    st.html(highlight_html(text, weights))

The colours are in app/style.css. A word gets the class "for" or "against" and one of
three strengths, compared with the strongest word of the same post.
"""

import html
import re

# A word with less than 10% of the strongest weight is not highlighted
MIN_SHARE = 0.1
# If even the strongest word changes the probability by less than this, no word mattered
MIN_WEIGHT = 0.001


def clear_weights(weights: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Keep the words with a clear influence; empty if no word had one."""
    strongest = max((abs(weight) for _, weight in weights), default=0)
    if strongest < MIN_WEIGHT:
        return []
    return [(word, weight) for word, weight in weights if abs(weight) >= MIN_SHARE * strongest]


def mark(word: str, weight: float, strongest: float) -> str:
    """One highlighted word. The weight appears when the mouse is over it."""
    side = "for" if weight > 0 else "against"
    share = abs(weight) / strongest
    strength = "strong" if share > 2 / 3 else "medium" if share > 1 / 3 else "light"
    return f'<mark class="{side} {strength}" title="weight {weight:+.3f}">{html.escape(word)}</mark>'


def highlight_html(text: str, weights: list[tuple[str, float]], words_read: int | None = None) -> str:
    """The post as HTML, with every word from `weights` highlighted.

    words_read  how many words of the post the model reads (None = all of them);
                the rest is shown in grey and never highlighted

    The text is split at the same places as in LIME (\\w+), so every word is found again.
    Everything the user typed is escaped: HTML in a post is shown, not executed.
    """
    lookup = dict(weights)
    strongest = max((abs(weight) for weight in lookup.values()), default=0)

    parts = []
    words_seen = 0
    unread = False
    for i, piece in enumerate(re.split(r"(\w+)", text)):
        is_word = i % 2 == 1  # split() with a group returns: between, word, between, word, ...
        if is_word:
            if words_seen == words_read:
                unread = True
                parts.append('<span class="unread">')
                words_read = None  # open the grey part only once
            words_seen += 1
        weight = lookup.get(piece.lower()) if is_word and not unread else None
        parts.append(html.escape(piece) if weight is None else mark(piece, weight, strongest))
    if unread:
        parts.append("</span>")
    return f'<div class="post">{"".join(parts)}</div>'
