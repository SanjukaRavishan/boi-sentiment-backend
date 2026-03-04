import re


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    # Remove URLs
    text = re.sub(r'https?://\S+', ' ', text)
    # Remove t.co links
    text = re.sub(r't\.co/\S+', ' ', text)

    # Remove leading dots (example: .@IMFLive)
    text = re.sub(r'^\.+', '', text)

    # Remove ONLY the @ symbol, keep the word
    text = text.replace('@', '')

    # Remove only the '#' symbol
    text = text.replace('#', '')

    # Remove new lines
    text = re.sub(r'[\r\n]+', ' ', text)

    # Remove non-ASCII junk characters
    text = text.encode('ascii', 'ignore').decode('ascii')

    # Remove stray punctuation at start
    text = text.lstrip(' .-')

    # Collapse spaces
    text = re.sub(r'\s+', ' ', text)

    # Trim quotes and spaces
    text = text.strip().strip('"').strip("'")

    return text.lower()