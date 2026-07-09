import re
import string

_CORPORATE_SUFFIXES = {
    "corporation",
    "corp",
    "incorporated",
    "inc",
    "llc",
    "lp",
    "ltd",
    "limited",
    "co",
    "company",
}


def split_into_words(text: str) -> list[str]:
    return text.split()


def join_words(words: list[str]) -> str:
    return " ".join(words)


def normalize_entity_text(text: str) -> str:
    """Lowercases, strips punctuation, and drops a trailing corporate suffix
    (e.g. "Acme Corp." -> "acme") so that aliases of the same entity that
    differ only in casing, punctuation, or legal suffix normalize to the same
    string.
    """
    stripped = text.translate(str.maketrans("", "", string.punctuation)).lower()
    words = stripped.split()
    if words and words[-1] in _CORPORATE_SUFFIXES:
        words = words[:-1]
    return " ".join(words)


def entity_initials(text: str) -> str:
    """Initials of a multi-word phrase, ignoring a trailing corporate suffix,
    e.g. "International Business Machines Corporation" -> "IBM".
    """
    stripped = text.translate(str.maketrans("", "", string.punctuation))
    words = [w for w in stripped.split() if w]
    if words and words[-1].lower() in _CORPORATE_SUFFIXES:
        words = words[:-1]
    return "".join(w[0].upper() for w in words if re.match(r"[A-Za-z]", w))
