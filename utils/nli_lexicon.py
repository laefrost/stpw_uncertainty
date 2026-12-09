"""WordNet lookups and sentence sources behind ``generate_nli_pairs.py``.

The pair generator swaps the last word of a sentence prefix for a related word and
labels the pair by the relation: synonyms entail, antonyms (and taxonomic siblings)
contradict, unrelated words of the same part of speech are neutral. Everything that
touches WordNet or the NLTK corpora lives here; the generator itself only decides
*which* cut points to use and how to assemble the pairs.

Importing the module fetches the NLTK resources it needs (tokenizer, tagger,
WordNet) if they are not on disk; ``sentences_from_corpus`` fetches its corpus on
first use.
"""
import itertools
import random
import re
from collections import defaultdict
from typing import Optional

import nltk


# ---------------------------------------------------------------------------
# NLTK resource bootstrap
# ---------------------------------------------------------------------------

_REQUIRED_RESOURCES = [
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]


def ensure_resources(extra: list[tuple] = None):
    """Download every ``(path, package)`` of ``_REQUIRED_RESOURCES`` (+ ``extra``) that
    ``nltk.data.find`` cannot locate."""
    for path, name in (_REQUIRED_RESOURCES + (extra or [])):
        try:
            nltk.data.find(path)
        except LookupError:
            print(f"Downloading NLTK resource: {name} ...")
            nltk.download(name, quiet=True)


ensure_resources()

from nltk.corpus import wordnet as wn  # noqa: E402  (needs the download above)


# ---------------------------------------------------------------------------
# POS constants
# ---------------------------------------------------------------------------

PENN_TO_WN = {"J": wn.ADJ, "V": wn.VERB, "N": wn.NOUN, "R": wn.ADV}

# Lazily built index: str(pos) -> {lexname -> [lemma_names]}. WordNet lexnames are
# semantic-field labels (noun.animal, noun.artifact, verb.motion, ...); words from a
# *different* lexname are unrelated while keeping the POS, so substituting them keeps
# the prefix grammatical.
_LEXNAME_INDEX: dict[str, dict[str, list[str]]] = {}


def penn_to_wn(tag: str) -> Optional[str]:
    """The WordNet POS of a Penn tag (``NN`` -> noun, ``VBD`` -> verb, ...), else None."""
    return PENN_TO_WN.get(tag[0]) if tag else None


# ---------------------------------------------------------------------------
# Candidate filter
# ---------------------------------------------------------------------------

def is_valid_substitute(word: str) -> bool:
    """Accept only clean, single-token, alphabetic words of reasonable length."""
    return (word.replace("-", "").isalpha()
            and 2 <= len(word) <= 25
            and "_" not in word
            and " " not in word)


# ---------------------------------------------------------------------------
# WordNet relation lookups
# Verbs use only the first (most frequent) synset to limit polysemy noise.
# ---------------------------------------------------------------------------

def _pick_synsets(word: str, pos) -> list:
    synsets = wn.synsets(word, pos=pos)
    return synsets[:1] if pos == wn.VERB and synsets else synsets


def _lemma_names(synsets: list, exclude: str = "") -> list[str]:
    seen = {exclude.lower()}
    names = []
    for s in synsets:
        for lemma in s.lemmas():
            name = lemma.name().replace("_", " ")
            if is_valid_substitute(name) and name.lower() not in seen:
                seen.add(name.lower())
                names.append(name)
    return names


def get_antonyms(word: str, pos) -> list[str]:
    results, seen = [], {word.lower()}
    for synset in _pick_synsets(word, pos):
        for lemma in synset.lemmas():
            for ant in lemma.antonyms():
                name = ant.name().replace("_", " ")
                if is_valid_substitute(name) and name.lower() not in seen:
                    seen.add(name.lower())
                    results.append(name)
    return results


def get_synonyms(word: str, pos) -> list[str]:
    results, seen = [], {word.lower()}
    for synset in _pick_synsets(word, pos):
        for lemma in synset.lemmas():
            name = lemma.name().replace("_", " ")
            if is_valid_substitute(name) and name.lower() not in seen:
                seen.add(name.lower())
                results.append(name)
    return results


def get_hypernyms(word: str, pos) -> list[str]:
    synsets = _pick_synsets(word, pos)
    return _lemma_names(list(itertools.chain.from_iterable(s.hypernyms() for s in synsets)),
                        exclude=word)


def get_hyponyms(word: str, pos) -> list[str]:
    synsets = _pick_synsets(word, pos)
    return _lemma_names(list(itertools.chain.from_iterable(s.hyponyms() for s in synsets)),
                        exclude=word)


def get_co_hyponyms(word: str, pos) -> list[str]:
    """Taxonomic siblings: the other hyponyms of the word's hypernyms."""
    seen = {word.lower()}
    results = []
    for s in _pick_synsets(word, pos):
        # nltk keeps synset pointers in sets, so hypernyms() / hyponyms() come back in
        # hash order (different in every process). Sort them so the same --seed
        # yields the same pairs.
        for hyper in sorted(s.hypernyms(), key=lambda x: x.name()):
            for sibling in sorted(hyper.hyponyms(), key=lambda x: x.name()):
                if sibling == s:
                    continue
                for lemma in sibling.lemmas():
                    name = lemma.name().replace("_", " ")
                    if is_valid_substitute(name) and name.lower() not in seen:
                        seen.add(name.lower())
                        results.append(name)
    return results


def _build_lexname_index(pos) -> None:
    """Populate ``_LEXNAME_INDEX[str(pos)]`` with ``{lexname: [lemma_names]}`` (once per POS)."""
    idx: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for s in wn.all_synsets(pos=pos):
        for lemma in s.lemmas():
            name = lemma.name().replace("_", " ")
            if is_valid_substitute(name) and name.lower() not in seen:
                seen.add(name.lower())
                idx[s.lexname()].append(name)
    _LEXNAME_INDEX[str(pos)] = dict(idx)


def get_unrelated_words(word: str, pos, n: int = 6, rng: random.Random = None) -> list[str]:
    """Up to ``n`` same-POS words from a *different* WordNet lexname (semantic field).

    Semantically unrelated to ``word`` while sharing its POS, so the substituted
    prefix stays grammatical. Label: neutral.
    """
    if rng is None:
        rng = random.Random()
    pos_key = str(pos)
    if pos_key not in _LEXNAME_INDEX:
        _build_lexname_index(pos)
    own_lexnames = {s.lexname() for s in _pick_synsets(word, pos)}
    idx = _LEXNAME_INDEX[pos_key]
    other_lexnames = [ln for ln in idx if ln not in own_lexnames]

    # Every lemma directly related to the word is excluded.
    direct_related: set[str] = {word.lower()}
    for s in _pick_synsets(word, pos):
        for lemma in s.lemmas():
            direct_related.add(lemma.name().replace("_", " ").lower())
            for ant in lemma.antonyms():
                direct_related.add(ant.name().replace("_", " ").lower())

    seen = {word.lower()}

    def _is_clean(name: str) -> bool:
        return (name[0].islower() and "-" not in name
                and name.lower() not in seen and name.lower() not in direct_related)

    rng.shuffle(other_lexnames)
    results = []
    if other_lexnames:
        for lexname in other_lexnames:
            if len(results) >= n:
                break
            pool = idx[lexname]
            for name in rng.sample(pool, min(len(pool), n * 4)):
                if _is_clean(name):
                    seen.add(name.lower())
                    results.append(name)
                if len(results) >= n:
                    break
    else:
        # A POS with a single lexname (adv.all): draw from the whole same-POS pool.
        full_pool = [w for ws in idx.values() for w in ws]
        rng.shuffle(full_pool)
        for name in full_pool:
            if _is_clean(name):
                seen.add(name.lower())
                results.append(name)
            if len(results) >= n:
                break
    return results[:n]


# ---------------------------------------------------------------------------
# Random same-POS words (cross-type neutral swaps)
# ---------------------------------------------------------------------------

def article_agrees(article: Optional[str], word: str) -> bool:
    """Whether ``word`` is grammatical right after ``article`` (a / an / the).

    Keeps the a/an distinction ("a sailor", "an artist"); ``the`` and a missing
    article accept anything.
    """
    if not article:
        return True
    a = article.lower()
    if a == "the":
        return True
    starts_vowel = word[:1].lower() in "aeiou"
    if a == "a":
        return not starts_vowel
    if a == "an":
        return starts_vowel
    return True


def random_words_of_pos(pos, n: int, rng: random.Random, exclude=(),
                        article: Optional[str] = None) -> list[str]:
    """Up to ``n`` random clean, single-token, lower-case words of the given WordNet POS
    that agree with ``article``."""
    pos_key = str(pos)
    if pos_key not in _LEXNAME_INDEX:
        _build_lexname_index(pos)
    pool = [w for ws in _LEXNAME_INDEX[pos_key].values() for w in ws]
    rng.shuffle(pool)
    excl = {e.lower() for e in exclude}
    results = []
    for w in pool:
        wl = w.lower()
        if (wl in excl or " " in w or "-" in w or not w[:1].islower()
                or not article_agrees(article, w)):
            continue
        excl.add(wl)
        results.append(w)
        if len(results) >= n:
            break
    return results


# ---------------------------------------------------------------------------
# Sentence sources: text -> clean sentences
# ---------------------------------------------------------------------------

_MIN_SENT_TOKENS = 5
_MAX_SENT_TOKENS = 40
_BAD_SENT_RE = re.compile(r'[|\\@#^*~<>{}]|https?://')   # URLs, markdown noise


def _clean_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def _is_good_sentence(sent: str) -> bool:
    tokens = sent.split()
    return (_MIN_SENT_TOKENS <= len(tokens) <= _MAX_SENT_TOKENS
            and sent[0].isupper()
            and not _BAD_SENT_RE.search(sent)
            and sent[-1] in ".!?")


def sentences_from_text(text: str) -> list[str]:
    """Split raw text into clean, quality-filtered sentences (5-40 tokens, capitalised,
    terminal punctuation, no URL / markup noise)."""
    return [s for s in nltk.sent_tokenize(_clean_text(text)) if _is_good_sentence(s)]


def sentences_from_corpus(corpus_name: str, corpus_file: str = None,
                          corpus_category: str = None, max_sents: int = None) -> list[str]:
    """Sentences of an NLTK built-in corpus: ``gutenberg`` (optionally one ``corpus_file``)
    or ``brown`` (optionally one ``corpus_category`` or ``corpus_file``)."""
    corpus_name = corpus_name.lower()
    if corpus_name == "gutenberg":
        ensure_resources([("corpora/gutenberg", "gutenberg")])
        from nltk.corpus import gutenberg
        fileids = [corpus_file] if corpus_file else gutenberg.fileids()
        sents = sentences_from_text(" ".join(gutenberg.raw(f) for f in fileids))
    elif corpus_name == "brown":
        ensure_resources([("corpora/brown", "brown")])
        from nltk.corpus import brown
        kwargs = {}
        if corpus_category:
            kwargs["categories"] = corpus_category
        elif corpus_file:
            kwargs["fileids"] = corpus_file
        raw_sents = brown.sents(**kwargs) if kwargs else brown.sents()
        sents = sentences_from_text(" ".join(" ".join(s) for s in raw_sents))
    else:
        raise ValueError(f"Unknown corpus '{corpus_name}'. Supported: gutenberg, brown.")
    if max_sents and len(sents) > max_sents:
        sents = sents[:max_sents]
    print(f"Loaded {len(sents)} sentences from corpus '{corpus_name}'.")
    return sents
