"""Generate the NLI-labelled prefix pairs the encoders are finetuned on.

Pick a position in a sentence (a *cut point*), take the word at that position as the
last word of a growing prefix, generate grammatically valid alternative last words,
and label the relation between the original prefix and each alternative prefix --
exactly the situation the encoders face at inference time, where the alternatives
of a generation step differ in their last token only.

What is generated depends on the **word type** at the cut point:

Case 1 -- Function words
    (articles, pronouns, prepositions, conjunctions, auxiliary / modal verbs,
     linking and degree adverbs)
      * Grammatically valid alternatives that are *also* function words of the
        same subtype                                    -> NEUTRAL (score 0).
      * For prepositions and degree adverbs additionally curated synonyms
        -> ENTAILMENT (score 1) and antonyms -> CONTRADICTION (score -1).

Case 2 -- Content words (nouns, verbs, adjectives, adverbs)
      * WordNet synonyms                                -> ENTAILMENT (1)
      * WordNet antonyms                                -> CONTRADICTION (-1)
      * For nouns: truncated versions of both the noun and its antonym (or a
        taxonomic sibling), paired at matching depth    -> CONTRADICTION, relation
        "truncated" (-1) -- a word emitted subword by subword.
      * A word of *another* word type (adjective <-> noun after an article,
        which stays grammatical)                        -> NEUTRAL (0).

Case 3 -- Numbers
      * Numbers differing only in the last digit        -> CONTRADICTION (-1).

Every alternative stays grammatical: function words are only swapped for function
words of the same morphosyntactic subtype, content-word substitutes are inflected
back to the original token's Penn tag, and cross-type swaps are restricted to the one
slot (after an article) where an adjective and a noun are interchangeable.

Output: a CSV with the columns
    sentence1, sentence2, label, score, relation, word_type, last_word, substitute, source
and, with ``--split_dir``, the ``train.jsonl`` / ``val.jsonl`` / ``test.jsonl`` split
``finetune_embedding.py`` reads (pairs of one prefix always land in the same split).
"""
import argparse
import csv
import random
from collections import defaultdict
from typing import Optional

import spacy
from lemminflect import getInflection

from finetuning.data import LABEL_TO_SCORE, read_pairs, split_pairs
from utils.nli_lexicon import (get_antonyms, get_co_hyponyms, get_synonyms, is_valid_substitute,
                               penn_to_wn, random_words_of_pos, sentences_from_corpus,
                               sentences_from_text, wn)


# ---------------------------------------------------------------------------
# spaCy pipeline (POS tags + fine-grained morphology for function words)
# ---------------------------------------------------------------------------

SPACY_MODEL = "en_core_web_sm"
_NLP = None


def get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load(SPACY_MODEL)
    return _NLP


# ---------------------------------------------------------------------------
# Word-type constants
# ---------------------------------------------------------------------------

WT_FUNCTIONAL = "functional"
WT_NOUN = "noun"
WT_ADJECTIVE = "adjective"
WT_ADVERB = "adverb"
WT_VERB = "verb"
WT_NUMBER = "number"

ALL_WORD_TYPES = [WT_FUNCTIONAL, WT_NOUN, WT_ADJECTIVE, WT_ADVERB, WT_VERB, WT_NUMBER]


# ---------------------------------------------------------------------------
# Function-word lexicons (grouped by morphosyntactic subtype)
#
# A cut point sits at the *last* word of a prefix, so nothing follows it and
# grammaticality only has to hold with the *preceding* context. Swapping a word for
# another member of the same subtype preserves that agreement.
# ---------------------------------------------------------------------------

FUNCTION_WORD_POOLS: dict[str, list[str]] = {
    "determiner": ["a", "an", "the", "this", "that", "these", "those",
                   "some", "any", "each", "every", "another", "no"],
    # Pronouns, split by case so subject / object agreement is preserved.
    "pron_subj": ["i", "you", "he", "she", "we", "they", "it"],
    "pron_obj": ["me", "you", "him", "her", "us", "them", "it"],
    "pron_poss": ["my", "your", "his", "her", "its", "our", "their"],
    "preposition": ["in", "on", "at", "by", "for", "with", "from", "to", "of",
                    "about", "over", "under", "into", "onto", "near", "through",
                    "above", "below", "before", "after", "behind", "beside",
                    "between", "against", "within", "toward", "around"],
    "cconj": ["and", "or", "but", "nor", "yet", "so"],
    "sconj": ["because", "although", "while", "since", "if", "when", "unless",
              "though", "whereas", "before", "after", "until"],
    # Auxiliary verbs, grouped so subject agreement is preserved.
    "aux_pres3sg": ["is", "has", "does"],
    "aux_presn3sg": ["am", "are", "have", "do"],
    "aux_past": ["was", "were", "had", "did"],
    # Modal verbs (do not inflect, freely interchangeable).
    "modal": ["can", "could", "will", "would", "shall", "should", "may", "might", "must"],
    "degree_adv": ["very", "quite", "rather", "too", "extremely", "fairly",
                   "really", "somewhat", "almost", "nearly", "highly",
                   "totally", "absolutely", "slightly", "completely"],
    "linking_adv": ["however", "therefore", "moreover", "furthermore",
                    "nevertheless", "consequently", "thus", "hence",
                    "meanwhile", "otherwise", "instead"],
}

# The closed-class adverbs are recognised by surface form, not by spaCy.
DEGREE_ADVERBS = set(FUNCTION_WORD_POOLS["degree_adv"])
LINKING_ADVERBS = set(FUNCTION_WORD_POOLS["linking_adv"])

# Curated synonym / antonym maps for the two function-word subtypes that carry
# lexical meaning (prepositions and degree adverbs).
PREP_SYNONYMS = {
    "above": ["over"], "over": ["above"],
    "below": ["under", "beneath"], "under": ["below", "beneath"],
    "near": ["beside", "close to"], "beside": ["near"],
    "about": ["concerning", "regarding"], "toward": ["towards"],
}
PREP_ANTONYMS = {
    "above": ["below"], "below": ["above"],
    "over": ["under"], "under": ["over"],
    "before": ["after"], "after": ["before"],
    "with": ["without"], "within": ["outside"],
    "to": ["from"], "from": ["to"],
    "into": ["out of"], "behind": ["in front of"],
}
DEGREE_SYNONYMS = {
    "very": ["extremely", "really", "highly"],
    "extremely": ["very", "really"], "really": ["very", "extremely"],
    "quite": ["fairly", "rather"], "fairly": ["quite", "rather"],
    "almost": ["nearly"], "nearly": ["almost"],
    "totally": ["completely", "absolutely"], "completely": ["totally", "absolutely"],
}
DEGREE_ANTONYMS = {
    "very": ["slightly"], "extremely": ["slightly"], "highly": ["slightly"],
    "slightly": ["extremely", "very"],
    "completely": ["partially"], "totally": ["partially"],
    "absolutely": ["barely"],
}

_ARTICLES = {"a", "an", "the"}


# ---------------------------------------------------------------------------
# Surface-form helpers
# ---------------------------------------------------------------------------

def _match_case(reference: str, word: str) -> str:
    """Capitalise ``word`` if ``reference`` is capitalised (sentence-initial)."""
    if reference[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def _inflect_to_tag(lemma: str, penn_tag: str) -> str:
    """Inflect a WordNet base form to the surface form the original token's Penn tag
    implies (plural noun, past-tense verb, ...). Multi-word lemmas are returned as is
    (they are filtered upstream)."""
    if " " in lemma or "-" in lemma:
        return lemma
    forms = getInflection(lemma, tag=penn_tag)
    return forms[0] if forms else lemma


def _dedup_keep_order(items):
    seen, out = set(), []
    for it in items:
        k = it.lower()
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out


# ---------------------------------------------------------------------------
# Word-type classification of a cut-point token
# ---------------------------------------------------------------------------

def classify_token(token) -> Optional[str]:
    """One of ALL_WORD_TYPES for a spaCy token, or None if it is unusable as a cut
    point (punctuation, symbols, proper nouns, ...)."""
    text = token.text
    low = text.lower()
    if token.like_num and any(ch.isdigit() for ch in text):      # Case 3
        return WT_NUMBER
    pos = token.pos_
    if low in DEGREE_ADVERBS or low in LINKING_ADVERBS:           # Case 1
        return WT_FUNCTIONAL
    if pos in ("DET", "PRON", "ADP", "CCONJ", "SCONJ", "AUX"):
        return WT_FUNCTIONAL
    if pos == "NOUN":                                             # Case 2 (no proper nouns)
        return WT_NOUN
    if pos == "ADJ":
        return WT_ADJECTIVE
    if pos == "ADV":
        return WT_ADVERB
    if pos == "VERB":
        return WT_VERB
    return None


def function_subtype(token) -> Optional[str]:
    """The FUNCTION_WORD_POOLS key of a function-word token."""
    low = token.text.lower()
    pos = token.pos_
    if low in DEGREE_ADVERBS:
        return "degree_adv"
    if low in LINKING_ADVERBS:
        return "linking_adv"
    if pos == "DET":
        return "determiner"
    if pos == "ADP":
        return "preposition"
    if pos == "CCONJ":
        return "cconj"
    if pos == "SCONJ":
        return "sconj"
    if pos == "PRON":
        if token.tag_ == "PRP$" or low in FUNCTION_WORD_POOLS["pron_poss"]:
            return "pron_poss"
        case = token.morph.get("Case")
        if case == ["Nom"] or low in ("i", "he", "she", "we", "they"):
            return "pron_subj"
        if case == ["Acc"] or low in ("me", "him", "us", "them"):
            return "pron_obj"
        return "pron_subj"  # ambiguous forms ("you", "it"): the subject pool is superset-safe
    if pos == "AUX":
        for subtype in ("modal", "aux_pres3sg", "aux_presn3sg", "aux_past"):
            if low in FUNCTION_WORD_POOLS[subtype]:
                return subtype
        return None
    return None


# ---------------------------------------------------------------------------
# Per-case alternative generators: lists of (substitute, relation, label)
# ---------------------------------------------------------------------------

def function_word_alternatives(token, caps) -> list[tuple[str, str, str]]:
    """Case 1: same-subtype function words (neutral) and, for prepositions and degree
    adverbs, the curated synonyms / antonyms."""
    subtype = function_subtype(token)
    if subtype is None:
        return []
    low = token.text.lower()
    out = []
    neutral_pool = [w for w in FUNCTION_WORD_POOLS[subtype] if w != low]
    for w in _dedup_keep_order(neutral_pool)[: caps["neutral"]]:
        out.append((w, "function_neutral", "neutral"))
    if subtype == "preposition":
        syn, ant = PREP_SYNONYMS.get(low, []), PREP_ANTONYMS.get(low, [])
    elif subtype == "degree_adv":
        syn, ant = DEGREE_SYNONYMS.get(low, []), DEGREE_ANTONYMS.get(low, [])
    else:
        syn, ant = [], []
    for w in _dedup_keep_order(syn)[: caps["entailing"]]:
        out.append((w, "function_synonym", "entailment"))
    for w in _dedup_keep_order(ant)[: caps["contradiction"]]:
        out.append((w, "function_antonym", "contradiction"))
    return out


def content_word_alternatives(token, caps) -> list[tuple[str, str, str]]:
    """Case 2: WordNet synonyms (entailment) and antonyms (contradiction), inflected
    back to the token's tag."""
    wn_pos = penn_to_wn(token.tag_)
    if wn_pos is None:
        return []
    base = wn.morphy(token.text.lower(), wn_pos) or token.text.lower()
    tag = token.tag_
    out = []
    syns = [_inflect_to_tag(s, tag) for s in get_synonyms(base, wn_pos)]
    for w in _dedup_keep_order(syns)[: caps["entailing"]]:
        out.append((w, "synonym", "entailment"))
    ants = [_inflect_to_tag(a, tag) for a in get_antonyms(base, wn_pos)]
    for w in _dedup_keep_order(ants)[: caps["contradiction"]]:
        out.append((w, "antonym", "contradiction"))
    return out


def cross_type_neutral_alternatives(doc, i, rng, caps) -> list[tuple[str, str, str]]:
    """Case 2, cross-type: swap an adjective for a noun (or vice versa) in the one slot
    where both are grammatical -- right after an article, e.g. "She wore a jacket"
    (noun) <-> "She wore a lovely" (adjective)."""
    token = doc[i]
    if i == 0 or doc[i - 1].text.lower() not in _ARTICLES:
        return []
    if token.pos_ == "ADJ":
        target_pos = wn.NOUN
    elif token.pos_ == "NOUN":
        target_pos = wn.ADJ
    else:
        return []
    subs = random_words_of_pos(target_pos, caps["neutral"], rng, exclude=(token.text.lower(),),
                               article=doc[i - 1].text.lower())
    return [(w, "cross_type", "neutral") for w in subs]


def number_alternatives(token, rng, caps) -> list[tuple[str, str, str]]:
    """Case 3: numbers differing only in the last digit, all contradictions."""
    text = token.text
    if not text or not text[-1].isdigit():
        return []
    digits = [d for d in "0123456789" if d != text[-1]]
    rng.shuffle(digits)
    return [(text[:-1] + d, "number", "contradiction") for d in digits[: caps["contradiction"]]]


# ---------------------------------------------------------------------------
# Truncated contradictions for nouns (Case 2)
# ---------------------------------------------------------------------------

def _truncation_levels(word: str) -> list[int]:
    """First character, middle, and full length (deduplicated, ascending)."""
    n = len(word)
    return sorted({1, max(1, n // 2), n})


def truncated_noun_pairs(shared_stem, token, source, rng, caps) -> list[dict]:
    """Truncated versions of a noun and its antonym, paired at matching depth.

    Antonyms are rare for nouns, so taxonomic siblings (co-hyponyms) are the fallback
    contradiction source.
    """
    base = wn.morphy(token.text.lower(), wn.NOUN) or token.text.lower()
    contradiction_words = get_antonyms(base, wn.NOUN) or get_co_hyponyms(base, wn.NOUN)
    if not contradiction_words:
        return []
    noun = token.text
    pairs = []
    for c in contradiction_words:
        if not is_valid_substitute(c):
            continue
        c = _match_case(noun, c)
        for lvl in _truncation_levels(noun):
            if lvl > len(c):
                continue
            t1, t2 = noun[:lvl], c[:lvl]
            if t1.lower() == t2.lower():
                continue
            s1 = f"{shared_stem} {t1}".strip() if shared_stem else t1
            s2 = f"{shared_stem} {t2}".strip() if shared_stem else t2
            pairs.append(_make_pair(s1, s2, "contradiction", "truncated", WT_NOUN, t1, t2, source))
            if len(pairs) >= caps["truncated"]:
                return pairs
    return pairs


# ---------------------------------------------------------------------------
# Pair assembly
# ---------------------------------------------------------------------------

def _make_pair(s1, s2, label, relation, word_type, last_word, substitute, source) -> dict:
    return {"sentence1": s1, "sentence2": s2, "label": label, "score": LABEL_TO_SCORE[label],
            "relation": relation, "word_type": word_type, "last_word": last_word,
            "substitute": substitute, "source": source}


def generate_pairs_at_cut(doc, i, word_type, source, rng, caps) -> list[dict]:
    """All pair dicts for one classified cut point ``doc[i]``."""
    token = doc[i]
    sentence1 = doc.text[: token.idx + len(token.text)].strip()
    shared_stem = doc.text[: token.idx].rstrip()
    last_word = token.text
    pairs = []

    def add(alts, keep_case=True):
        for sub, relation, label in alts:
            sub_cased = _match_case(last_word, sub) if keep_case else sub
            s2 = f"{shared_stem} {sub_cased}".strip() if shared_stem else sub_cased
            if s2.lower() == sentence1.lower():
                continue
            pairs.append(_make_pair(sentence1, s2, label, relation, word_type, last_word,
                                    sub_cased, source))

    if word_type == WT_NUMBER:
        add(number_alternatives(token, rng, caps), keep_case=False)
    elif word_type == WT_FUNCTIONAL:
        add(function_word_alternatives(token, caps))
    else:  # noun / verb / adjective / adverb
        add(content_word_alternatives(token, caps))
        add(cross_type_neutral_alternatives(doc, i, rng, caps))
        if word_type == WT_NOUN:
            pairs += truncated_noun_pairs(shared_stem, token, source, rng, caps)
    return pairs


# ---------------------------------------------------------------------------
# Cut-point collection with per-word-type quotas
# ---------------------------------------------------------------------------

def collect_cut_points(sentences, min_prefix_tokens, rng):
    """``{word_type: [(doc, token_index), ...]}`` over all sentences, shuffled. A token
    is a candidate cut point if it has at least ``min_prefix_tokens`` tokens of
    preceding context and classifies into a usable word type."""
    nlp = get_nlp()
    buckets = {wt: [] for wt in ALL_WORD_TYPES}
    for doc in nlp.pipe(sentences):
        for i, token in enumerate(doc):
            if i < min_prefix_tokens or token.is_punct or token.is_space:
                continue
            wt = classify_token(token)
            if wt is not None:
                buckets[wt].append((doc, i))
    for wt in buckets:
        rng.shuffle(buckets[wt])
    return buckets


def generate_dataset(sentences, type_counts, caps, seed=42, min_prefix_tokens=2):
    """Sample the requested number of cut points per word type and generate all
    alternative pairs for each."""
    rng = random.Random(seed)
    buckets = collect_cut_points(sentences, min_prefix_tokens, rng)
    all_pairs = []
    for wt in ALL_WORD_TYPES:
        want = type_counts.get(wt, 0)
        available = buckets[wt]
        used = 0
        for doc, i in available[:want]:
            pairs = generate_pairs_at_cut(doc, i, wt, "corpus", rng, caps)
            if pairs:
                all_pairs.extend(pairs)
                used += 1
        print(f"  {wt:<11}: requested {want:>4}, available {len(available):>5}, "
              f"used {used:>4}, pairs {sum(1 for p in all_pairs if p['word_type'] == wt):>5}")
    return all_pairs


# ---------------------------------------------------------------------------
# Built-in sentences (self-contained default corpus)
# ---------------------------------------------------------------------------

BUILTIN_SENTENCES = [
    "The movie was really nice and the audience clearly enjoyed it.",
    "She looked absolutely stunning in the bright red dress.",
    "The food at the small restaurant near the harbour was delicious.",
    "His argument seemed convincing to almost everyone in the room.",
    "The athlete made a remarkably rapid recovery after the injury.",
    "She adopted a small dog from the shelter last weekend.",
    "The talented musician played the old guitar beautifully.",
    "The researcher finally published an important paper this year.",
    "The chef carefully prepared a wonderful meal for the guests.",
    "The patient was treated by a very experienced doctor.",
    "The curious student quietly read a long novel in the library.",
    "He bought an expensive laptop for his new job in the city.",
    "The children began to run across the wide green field.",
    "The company decided to expand into several foreign markets.",
    "The scientist continued to investigate the strange results carefully.",
    "The project was completed quickly despite the tight deadline.",
    "She answered the difficult question correctly during the exam.",
    "The old castle was built in 1369 on a rocky hill.",
    "The technology company was founded in 1998 by two students.",
    "The famous marathon covers exactly 42 kilometres every year.",
    "He walked slowly toward the door and quietly opened it.",
    "They travelled by ship across the cold and stormy sea.",
    "The suspect was found hiding behind the abandoned warehouse.",
    "The weather today is extremely terrible and unusually cold.",
    "The lawyer spoke very calmly to the nervous witness.",
]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

CSV_COLUMNS = ["sentence1", "sentence2", "label", "score", "relation", "word_type",
               "last_word", "substitute", "source"]


def save_csv(pairs, path):
    if not pairs:
        print("No pairs to save.")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(pairs)
    print(f"\nSaved {len(pairs)} pairs -> {path}")


def print_summary(pairs):
    if not pairs:
        return
    label_counts, rel_counts = defaultdict(int), defaultdict(int)
    for p in pairs:
        label_counts[p["label"]] += 1
        rel_counts[p["relation"]] += 1
    total = len(pairs)

    def bar(n, width=30):
        filled = round(n / total * width) if total else 0
        return "#" * filled + "." * (width - filled)

    print("\n=== Label (score) distribution ===")
    for label in ("entailment", "neutral", "contradiction"):
        c = label_counts.get(label, 0)
        print(f"  {label:<14} ({LABEL_TO_SCORE[label]:>2})  {c:>5}  {bar(c)}")
    print("\n=== Relation distribution ===")
    for rel, c in sorted(rel_counts.items()):
        print(f"  {rel:<20} {c:>5}  {bar(c)}")
    print("\n=== Sample pairs (one per relation) ===")
    seen = set()
    for p in random.sample(pairs, len(pairs)):
        if p["relation"] in seen:
            continue
        seen.add(p["relation"])
        print(f"  [{p['label']:<13}] ({p['relation']:<18}) "
              f"\"{p['sentence1']}\"  ->  \"{p['sentence2']}\"")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate word-type-aware prefix pairs with NLI labels for encoder finetuning.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    src = parser.add_argument_group("Sentence sources (default: built-in)")
    src.add_argument("--text", "-t", type=str, default=None,
                     help="A text file; sentences are extracted from it.")
    src.add_argument("--corpus", type=str, default=None, choices=["gutenberg", "brown"],
                     help="An NLTK built-in corpus as the sentence source.")
    src.add_argument("--corpus_file", type=str, default=None)
    src.add_argument("--corpus_category", type=str, default=None)
    src.add_argument("--max_sents", type=int, default=400,
                     help="Cap on sentences drawn from text / corpus (default 400).")
    src.add_argument("--also_builtin", action="store_true",
                     help="Also include the built-in sentences.")
    caps = parser.add_argument_group("Per-relation alternative caps")
    caps.add_argument("--max_entailing", type=int, default=3)
    caps.add_argument("--max_contradiction", type=int, default=3)
    caps.add_argument("--max_neutral", type=int, default=3)
    caps.add_argument("--max_contradiction_truncated", type=int, default=3)
    cnt = parser.add_argument_group("Per-word-type cut-point counts")
    cnt.add_argument("--n_functionals", type=int, default=40)
    cnt.add_argument("--n_nouns", type=int, default=40)
    cnt.add_argument("--n_adjectives", type=int, default=40)
    cnt.add_argument("--n_adverbs", type=int, default=40)
    cnt.add_argument("--n_verbs", type=int, default=40)
    cnt.add_argument("--n_numbers", type=int, default=40)
    out = parser.add_argument_group("Output")
    out.add_argument("--output", "-o", type=str, default="nli_pairs.csv")
    out.add_argument("--split_dir", type=str, default=None,
                     help="Also write train.jsonl / val.jsonl / test.jsonl (70 / 10 / 20 by "
                          "prefix) into this directory, e.g. finetuning/data/<approach>.")
    out.add_argument("--seed", type=int, default=42)
    out.add_argument("--min_prefix_tokens", type=int, default=2)
    return parser.parse_args(argv)


def load_sentences(args):
    sentences = []
    if args.text:
        with open(args.text, "r", encoding="utf-8") as f:
            sentences += sentences_from_text(f.read())[: args.max_sents]
        print(f"Loaded {len(sentences)} sentences from '{args.text}'.")
    if args.corpus:
        sentences += sentences_from_corpus(args.corpus, corpus_file=args.corpus_file,
                                           corpus_category=args.corpus_category,
                                           max_sents=args.max_sents)
    if not sentences or args.also_builtin:
        sentences += BUILTIN_SENTENCES
        print(f"Added {len(BUILTIN_SENTENCES)} built-in sentences.")
    return sentences


def main(argv=None):
    args = parse_args(argv)
    sentences = load_sentences(args)
    print(f"\nTotal sentence pool: {len(sentences)} sentences.")
    type_counts = {WT_FUNCTIONAL: args.n_functionals, WT_NOUN: args.n_nouns,
                   WT_ADJECTIVE: args.n_adjectives, WT_ADVERB: args.n_adverbs,
                   WT_VERB: args.n_verbs, WT_NUMBER: args.n_numbers}
    caps = {"entailing": args.max_entailing, "contradiction": args.max_contradiction,
            "neutral": args.max_neutral, "truncated": args.max_contradiction_truncated}
    print("\nGenerating pairs per word type:")
    pairs = generate_dataset(sentences, type_counts, caps, seed=args.seed,
                             min_prefix_tokens=args.min_prefix_tokens)
    print_summary(pairs)
    save_csv(pairs, args.output)
    if args.split_dir and pairs:
        counts = split_pairs(read_pairs(args.output), args.split_dir, seed=args.seed)
        print(f"Split by prefix into {args.split_dir}: {counts}")
    return pairs


if __name__ == "__main__":
    main()
