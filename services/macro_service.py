import re

MACRO_KEYWORDS = [
    "bomb", "attack", "cyclone", "flood",
    "earthquake", "riot", "war", "terror",
    "imf", "debt restructuring", "default"
]

def detect_macro(text):
    if not isinstance(text, str):
        return 0

    text_lower = text.lower()
    for kw in MACRO_KEYWORDS:
        # Use word boundary regex to match whole words only
        pattern = r'\b' + re.escape(kw) + r'\b'
        if re.search(pattern, text_lower):
            return 1
    return 0
