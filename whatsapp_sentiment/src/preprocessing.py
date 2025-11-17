import re
import unicodedata
try:
    import emoji
    def _demojize(text: str) -> str:
        return emoji.demojize(text)
except Exception:  # pragma: no cover
    def _demojize(text: str) -> str:
        return text

URL_RE = re.compile(r'https?://\S+')
NON_WORD_RE = re.compile(r'[^\w\s:]')
REPEAT_RE = re.compile(r'(.)\1{2,}')


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = unicodedata.normalize('NFKC', text)
    text = _demojize(text)
    text = URL_RE.sub('', text)
    text = NON_WORD_RE.sub(' ', text)
    text = REPEAT_RE.sub(r'\1', text)
    return text.lower().strip()
