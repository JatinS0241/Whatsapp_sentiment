try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate as _transliterate
except Exception:  # pragma: no cover
    sanscript = None
    _transliterate = None

LANG_TO_TARGET = {
    'hi': 'DEVANAGARI',  # Hindi
    'kn': 'KANNADA',     # Kannada
}


def transliterate_text(text: str, lang: str = 'hi') -> str:
    if not text or not isinstance(text, str):
        return text
    if _transliterate is None or sanscript is None:
        return text
    target = LANG_TO_TARGET.get(lang, 'DEVANAGARI')
    try:
        return _transliterate(text, getattr(sanscript, 'ITRANS'), getattr(sanscript, target))
    except Exception:
        return text
