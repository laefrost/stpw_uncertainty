"""Token-type classification of a generation step's alternative tokens.

Lives in its own module because both sides of the repository need it:
``compute_uncertainty.py`` builds the number / function-word / punctuation masks for
the VNE kernel masking from it, and the decoders type each step's candidates with
the same builders (``decoding.mbr_decoding.step_kernel_masks``).

:func:`function_word_reference` is the single set all of those decide against --
the hand-curated :data:`FUNCTION_WORDS` joined with NLTK's English stopwords.
NLTK is imported lazily inside :func:`nltk_stopwords` so the module itself stays
dependency-free (numpy + re) and importable offline.
"""
import logging
import re

import numpy as np

# Hand-curated closed class: articles/determiners, pronouns, prepositions,
# conjunctions, auxiliary & modal verbs, and linking/degree adverbs. One half of
# `function_word_reference()` below, which is what the masking actually matches
# against; kept separate so a run can be reproduced against this list alone.
FUNCTION_WORDS = frozenset({
    # articles / determiners
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "each",
    "every", "all", "both", "either", "neither",
    # pronouns
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "mine", "yours", "hers", "ours", "theirs",
    "myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves", "themselves",
    "who", "whom", "whose", "which", "what",
    # prepositions
    "in", "on", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up",
    "down", "of", "off", "over", "under", "again", "further", "onto", "upon",
    "within", "without", "toward", "towards", "among",
    # conjunctions
    "and", "but", "or", "nor", "so", "yet", "because", "although", "though", "while",
    "whereas", "if", "unless", "until", "since", "as", "whether",
    # auxiliary / modal verbs
    "be", "am", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must", "ought",
    # linking / degree adverbs
    "very", "too", "quite", "rather", "somewhat", "more", "most", "less", "least", "much",
    "however", "therefore", "thus", "hence", "moreover", "furthermore", "nevertheless",
    "also", "indeed", "just", "only", "even", "still", "almost", "nearly", "then",
})

# NLTK's English stopword list, used offline when the corpus cannot be loaded.
_FALLBACK_STOPWORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "each", "every",
    "no", "all", "both", "either", "neither", "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "its", "our", "their",
    "who", "whom", "whose", "which", "what", "in", "on", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "of", "off", "over", "under", "again",
    "and", "but", "or", "nor", "so", "yet", "because", "although", "though", "while",
    "if", "unless", "until", "since", "as", "whether", "be", "am", "is", "are", "was",
    "were", "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "doing", "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "very", "too", "more", "most", "less", "much", "also", "just", "only", "even",
    "then", "there", "here", "not", "s", "t",
})

# NLTK tokenizes contractions into stem + suffix and lists both halves, so its
# stopword set carries fragments that are not function words: the bare suffixes
# ('s', 't', 'd', 'm', 'o', 'y', 'll', 're', 've', 'ma') and the stems of negated
# auxiliaries ('don', 'won', 'isn', 'wasn', ...). Left in the reference set they
# fire on real tokens -- 'won' the verb, 'S'/'M'/'T' as name initials -- which is
# exactly the attribute-bearing material the masking is meant to keep. The full
# contractions NLTK also lists ("don't", "you've") stay in: those are real forms.
NLTK_CONTRACTION_FRAGMENTS = frozenset({
    "ain", "aren", "couldn", "d", "didn", "doesn", "don", "hadn", "hasn", "haven",
    "isn", "ll", "m", "ma", "mightn", "mustn", "needn", "o", "re", "s", "shan",
    "shouldn", "t", "ve", "wasn", "weren", "won", "wouldn", "y",
})

_nltk_stopword_set = None
_function_word_reference = None


def nltk_stopwords():
    """NLTK's English stopword set, loaded once (``_FALLBACK_STOPWORDS`` offline)."""
    global _nltk_stopword_set
    if _nltk_stopword_set is None:
        try:
            from nltk.corpus import stopwords
            _nltk_stopword_set = frozenset(stopwords.words("english"))
        except LookupError:
            try:
                import nltk
                nltk.download("stopwords", quiet=True)
                from nltk.corpus import stopwords
                _nltk_stopword_set = frozenset(stopwords.words("english"))
            except Exception:
                logging.warning("NLTK stopwords unavailable; falling back to the "
                                "built-in closed-class inventory.")
                _nltk_stopword_set = _FALLBACK_STOPWORDS
        except Exception:
            _nltk_stopword_set = _FALLBACK_STOPWORDS
    return _nltk_stopword_set


def function_word_reference():
    """The set every function-word decision in the pipeline is made against.

    ``FUNCTION_WORDS`` joined with :func:`nltk_stopwords` minus
    :data:`NLTK_CONTRACTION_FRAGMENTS`, each entry materialized lowercase,
    capitalized and upper case ('the', 'The', 'THE'); :func:`build_token_type_masks`
    lowercases before matching, so the cased forms are inert there. The fragment
    subtraction is applied to the NLTK side only: a word the hand-curated list
    vouches for stays in even if it is short ('a', 'i', 'no').

    What the union adds beyond ``FUNCTION_WORDS`` is then real function words NLTK
    has and the closed class did not -- 'not', 'such', 'when', 'where', 'there',
    'out', 'own', 'same', 'than', 'few' -- plus the cased forms.
    """
    global _function_word_reference
    if _function_word_reference is None:
        words = set(FUNCTION_WORDS) | (set(nltk_stopwords()) - NLTK_CONTRACTION_FRAGMENTS)
        cased = set()
        for w in words:
            cased.update((w.lower(), w.capitalize(), w.upper()))
        _function_word_reference = frozenset(cased)
    return _function_word_reference


_NUMBER_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?$")
_PUNCT_RE = re.compile(r"^[^\w\s]+$")

# ▁ = U+2581 (SentencePiece), Ġ = U+0120 (byte-level BPE space), Ċ = U+010A (BPE newline)
_WORD_MARKS = "\u2581\u0120\u010a"
_MARK_TABLE = str.maketrans({"\u2581": " ", "\u0120": " ", "\u010a": "\n"})


def _normalize_token_str(token_str):
    """Strip tokenizer word-boundary markers / whitespace and lowercase a token.

    Returns ``(norm, is_word_start, is_newline, is_punct)``.

    ``is_word_start`` is True when the raw token began a new word: a leading
    whitespace character, or a ``▁`` / ``Ġ`` / ``Ċ`` marker. A token with no
    such marker is a mid-word continuation and its type cannot be determined.
    ``is_newline`` is True only for whitespace-only tokens containing a line
    break. ``is_punct`` is True for tokens made entirely of non-word,
    non-space characters.
    """
    raw = token_str or ""
    is_word_start = bool(raw) and (raw[0].isspace() or raw[0] in _WORD_MARKS)
    expanded = raw.translate(_MARK_TABLE)
    norm = expanded.strip().lower()
    is_newline = bool(raw) and not norm #bool(raw) and not norm and ("\n" in expanded or "\r" in expanded)
    is_punct = bool(norm) and bool(_PUNCT_RE.match(norm))
    return norm, is_word_start, is_newline, is_punct


def alternative_word_starts(step):
    tokens = step.get('alternative_tokens_str') or []
    decoded = step.get('alternative_sequence_decoded') or []
    starts = np.zeros(len(tokens), dtype=bool)
    for i, tok in enumerate(tokens):
        _, marker, _, _ = _normalize_token_str(tok)
        if marker:
            starts[i] = True
            continue
        dec = decoded[i] if i < len(decoded) else None
        stripped = (tok or '').strip()
        if not dec or not stripped or not dec.endswith(stripped):
            continue  # nothing to go on: keep the marker rule's verdict
        prefix = dec[:len(dec) - len(stripped)]
        starts[i] = (prefix == '') or prefix[-1].isspace()
    return starts


#: Sentence-final punctuation (optionally followed by closing quotes / brackets), or a colon
#: (optionally closing a bold markdown label, ``**Longevity:**``): what follows is capitalised
#: whether or not it is a name.
_SENTENCE_END_RE = re.compile(r"(?:[.!?\u2026][\"'\u201d\u2019)\]]*|:\*{0,2})$")
#: A line holding only a markdown marker: heading (``###``), bullet (``*``, ``-``, ``+``,
#: ``\u2022``), numbered item, block quote or table cell -- the next word starts a heading or item.
_MARKDOWN_MARKER_RE = re.compile(r"#{1,6}|[-*+\u2022]|\d+[.)]|>|\|")
_OPENING_QUOTES = ('"', "\u201c")
_LEADING_SPECIAL_RE = re.compile(r"^(?:<[^>\s]+>\s*)+")


def step_is_sentence_start(step, s_index=None):
    """True when the alternatives of ``step`` begin a sentence, heading or list item -- where
    the capitalisation of a word says nothing about it being a name: the first step, an
    empty prefix, a prefix ending in a line break, sentence-final punctuation, a colon (also
    one closing a bold label), an opening double quote, or a markdown marker alone on its
    line (``###``, a bullet, ``1.``). A bold opener in running text (``the **American``) is
    not a boundary.

    Reads ``prev_seq_decoded`` (the decoded text before the step); falls back to the prefix
    of ``alternative_sequence_decoded``. With no text at all the step is treated as a
    sentence start, which switches the name rule off rather than on.
    """
    if s_index == 0:
        return True
    prefix = step.get('prev_seq_decoded')
    if prefix is None:
        decoded = step.get('alternative_sequence_decoded') or []
        tokens = step.get('alternative_tokens_str') or []
        for dec, tok in zip(decoded, tokens):
            stripped = (tok or '').translate(_MARK_TABLE).strip()   # the decoded text has no markers
            if dec and stripped and dec.endswith(stripped):
                prefix = dec[:len(dec) - len(stripped)]
                break
        if prefix is None:
            return True
    prefix = _LEADING_SPECIAL_RE.sub('', prefix)
    if prefix.endswith(('\n', '\r')):
        return True
    prefix = prefix.rstrip()
    if prefix == '' or _SENTENCE_END_RE.search(prefix) or prefix.endswith(_OPENING_QUOTES):
        return True
    last_line = prefix.rsplit('\n', 1)[-1].strip()
    return bool(_MARKDOWN_MARKER_RE.fullmatch(last_line))


def build_capitalized_ids(step, s_index=None):
    """Per-alternative name / title ids for the ``name_mask`` kernel rule.

    ``-1`` for every alternative that is not a capitalised word; otherwise an id that
    alternatives spelling the same word (case-folded) share, so two ``Paris`` pieces count
    as one name and are left to the embedder. Numbers, punctuation, whitespace, function
    words and mid-word pieces (no word-boundary marker: their case cannot be read off the
    piece) are never names. All ``-1`` when the step begins a sentence
    (:func:`step_is_sentence_start`). ``None`` when the step has no token strings.
    """
    token_strs = step.get('alternative_tokens_str')
    if not token_strs:
        return None
    n = len(token_strs)
    ids = np.full(n, -1, dtype=np.int64)
    if step_is_sentence_start(step, s_index):
        return ids
    reference = function_word_reference()
    word_starts = alternative_word_starts(step)
    groups = {}
    for i, ts in enumerate(token_strs):
        norm, _, is_newline, is_punct = _normalize_token_str(ts)
        if not norm or is_newline or is_punct or not word_starts[i]:
            continue
        if _NUMBER_RE.match(norm) or norm in reference:
            continue
        word = (ts or '').translate(_MARK_TABLE).strip()
        if not (word[:1].isalpha() and word[:1].isupper()):
            continue
        ids[i] = groups.setdefault(norm, len(groups))
    return ids


def build_token_type_masks(step, s_index=None):
    token_strs = step.get('alternative_tokens_str')
    if not token_strs:
        return None, None, None
    n = len(token_strs)
    number_mask = np.zeros(n, dtype=bool)
    function_mask = np.zeros(n, dtype=bool)
    punctuation_mask = np.zeros(n, dtype=bool)

    reference = function_word_reference()

    if s_index is None or s_index != 0:
        word_starts = alternative_word_starts(step)
    else:
        word_starts = np.ones(n, dtype=bool)
    assert len(word_starts) == n

    for i, ts in enumerate(token_strs):
        norm, _, is_newline, is_punct = _normalize_token_str(ts)
        if norm and _NUMBER_RE.match(norm):
            number_mask[i] = True
        elif word_starts[i] and norm in reference:
            function_mask[i] = True
        elif is_punct or is_newline:
            punctuation_mask[i] = True

    return number_mask, function_mask, punctuation_mask
