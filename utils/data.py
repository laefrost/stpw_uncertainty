"""Prompt sets: TriviaQA, the FactScore biography entities and LongFact (:func:`load_ds`)."""
from datasets import load_dataset
import json
import logging
import os
import random
import re
import requests

LONGFACT_REPO_URL = (
    'https://raw.githubusercontent.com/google-deepmind/long-form-factuality/main/longfact'
)
# Subset name -> folder in the LongFact repo. Both share the same set of categories.
LONGFACT_SUBSET_DIRS = {
    'objects': 'longfact-objects_gpt4_01-12-2024_noduplicates',
    'concepts': 'longfact-concepts_gpt4_01-10-2024_noduplicates',
}
LONGFACT_CACHE_DIR = 'data'
LONGFACT_CATEGORIES = [
    '20th-century-events', 'US-foreign-policy', 'accounting', 'architecture',
    'astronomy', 'biology', 'business-ethics', 'celebrities', 'chemistry',
    'clinical-knowledge', 'computer-science', 'computer-security', 'economics',
    'electrical-engineering', 'gaming', 'geography', 'global-facts', 'history',
    'immigration-law', 'international-law', 'jurisprudence', 'machine-learning',
    'management', 'marketing', 'mathematics', 'medicine', 'moral-disputes',
    'movies', 'music', 'philosophy', 'physics', 'prehistory', 'psychology',
    'public-relations', 'sociology', 'sports', 'virology', 'world-religions',
]


def load_longfact(subset='objects', exclude_categories=('celebrities',), cache_dir=LONGFACT_CACHE_DIR):
    """
    Loads the LongFact prompts of one subset from GitHub.

    Each category is stored as one `longfact-<subset>_<category>.jsonl` file; the files are
    downloaded once and cached under `cache_dir/<subset folder>/` for subsequent calls.

    Parameters
    ----------
    subset : str
        'objects' (gpt4_01-12-2024_noduplicates) or 'concepts' (gpt4_01-10-2024_noduplicates).
    exclude_categories : iterable of str
        Categories to skip, e.g. ('celebrities',).
    cache_dir : str
        Local directory the subset folders are cached in.

    Returns
    -------
    list of dict
        One entry per prompt with keys 'prompt' and 'category'.
    """
    if subset not in LONGFACT_SUBSET_DIRS:
        raise ValueError(f'Unknown LongFact subset {subset}; expected one of {list(LONGFACT_SUBSET_DIRS)}.')

    exclude_categories = set(exclude_categories or ())
    subset_dir = LONGFACT_SUBSET_DIRS[subset]
    local_dir = os.path.join(cache_dir, subset_dir)
    os.makedirs(local_dir, exist_ok=True)

    examples = []
    for category in LONGFACT_CATEGORIES:
        if category in exclude_categories:
            continue

        file_name = f'longfact-{subset}_{category}.jsonl'
        local_path = os.path.join(local_dir, file_name)
        if not os.path.exists(local_path):
            response = requests.get(f'{LONGFACT_REPO_URL}/{subset_dir}/{file_name}', timeout=60)
            response.raise_for_status()
            with open(local_path, 'w', encoding='utf-8') as f:
                f.write(response.text)

        with open(local_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                examples.append({'prompt': json.loads(line)['prompt'], 'category': category})

    return examples


def load_longfact_objects(exclude_categories=('celebrities',), cache_dir=LONGFACT_CACHE_DIR):
    """Loads the LongFact-Objects prompts; see `load_longfact`."""
    return load_longfact('objects', exclude_categories=exclude_categories, cache_dir=cache_dir)


def load_longfact_concepts(exclude_categories=('celebrities',), cache_dir=LONGFACT_CACHE_DIR):
    """Loads the LongFact-Concepts prompts; see `load_longfact`."""
    return load_longfact('concepts', exclude_categories=exclude_categories, cache_dir=cache_dir)


# Entity labels that never denote the object a LongFact-Objects prompt is about.
TOPIC_SKIP_ENT_LABELS = {'DATE', 'TIME', 'CARDINAL', 'ORDINAL', 'PERCENT', 'MONEY', 'QUANTITY'}
# Head nouns of the question stem itself ('What is the role of X?'), never the object.
TOPIC_GENERIC_CHUNKS = {
    'role', 'purpose', 'significance', 'controversy', 'function', 'impact', 'importance',
    'context', 'field', 'information', 'details', 'detail', 'history', 'background',
    'concept', 'event', 'events', 'case', 'issue', 'issues', 'use', 'uses', 'effect',
    'effects', 'term', 'process', 'story', 'plot', 'overview', 'key', 'main',
    'design', 'development', 'creation', 'origin', 'origins', 'characteristic',
    'characteristics', 'feature', 'features', 'implication', 'implications',
    'relevance', 'influence', 'dynamics', 'outcome', 'outcomes', 'insight', 'insights',
    'understanding', 'explanation', 'analysis', 'specifics', 'workings', 'aspect', 'aspects',
    'element', 'elements', 'factor', 'factors', 'type', 'types', 'example', 'examples',
    'way', 'ways', 'reason', 'reasons', 'benefit', 'benefits', 'challenge', 'challenges',
    'consideration', 'considerations', 'strategy', 'strategies', 'premise', 'discovery',
    'advancement', 'advancements', 'change', 'changes', 'policy', 'advance', 'advances',
    'exploration', 'depth', 'discussion', 'summary',
}
# (noun, governing verb) pairs where the noun is part of a fixed phrase, not a topic.
TOPIC_IDIOMS = {('light', 'shed'), ('account', 'take')}
# Nouns that introduce the concept in a LongFact-Concepts prompt ('the theory of X'), so the
# concept is what follows them. Kept apart from TOPIC_GENERIC_CHUNKS because for objects these
# are often part of the name itself ('Law of Conservation of Energy').
CONCEPT_DEFINITIONAL_HEADS = {
    'concept', 'theory', 'principle', 'phenomenon', 'idea', 'notion', 'doctrine', 'framework',
    'paradigm', 'hypothesis', 'process', 'method', 'technique', 'mechanism', 'model', 'practice',
    'law', 'evolution', 'emergence', 'rise', 'use', 'usage', 'application', 'implementation',
    'nature', 'definition',
}

_SPACY_NLP = None


def _get_spacy_nlp(spacy_model='en_core_web_sm'):
    """Loads (and caches) the spaCy pipeline used for topic extraction, or None if unavailable."""
    global _SPACY_NLP
    if _SPACY_NLP is None:
        try:
            import spacy
            _SPACY_NLP = spacy.load(spacy_model)
        except (ImportError, OSError):
            logging.warning(
                'spaCy model %s unavailable; falling back to the full prompt as topic.', spacy_model)
            _SPACY_NLP = False
    return _SPACY_NLP or None


def extract_topic(prompt, nlp=None):
    """
    Heuristically extracts the entity a LongFact-Objects prompt asks about.

    FactScorer uses `topics` for knowledge retrieval, so the topic has to be the object
    itself (e.g. 'Heisman Trophy'), not the question or its category. The prompts follow
    many different templates, so the object is taken as the longest named entity, falling
    back to the most proper-noun-heavy non-generic noun chunk, and finally to the prompt.

    Parameters
    ----------
    prompt : str
        A LongFact-Objects prompt.
    nlp : spacy.Language, optional
        Pipeline to reuse; loaded and cached on first use if not given.

    Returns
    -------
    str
        The extracted entity, or `prompt` if no candidate was found.
    """
    nlp = nlp or _get_spacy_nlp()
    if nlp is None:
        return prompt

    doc = nlp(prompt)

    entities = [ent for ent in doc.ents if ent.label_ not in TOPIC_SKIP_ENT_LABELS]
    if entities:
        entity = max(entities, key=lambda ent: len(ent.text))
        return _clean_topic(_expand_of_span(doc, entity)) or prompt

    candidates = []
    for chunk in doc.noun_chunks:
        tokens = [tok for tok in chunk if not tok.is_stop and tok.pos_ != 'DET']
        text = ' '.join(tok.text for tok in tokens)
        if not text or text.lower() in TOPIC_GENERIC_CHUNKS:
            continue
        n_proper = sum(tok.text[:1].isupper() for tok in tokens)
        candidates.append((n_proper, len(text), text))

    if candidates:
        return _clean_topic(max(candidates)[2]) or prompt
    return prompt


def extract_concept(prompt, nlp=None):
    """
    Heuristically extracts the concept a LongFact-Concepts prompt asks about.

    Concepts prompts are long and multi-clause ('Could you delve into the concept of dark
    matter, including ...'), and rarely contain a named entity, so the entity heuristic used
    for objects does not apply. Instead the first noun phrase that is not part of the question
    stem is taken, hopping over stem and definitional heads ('the concept of', 'the role of')
    and extending across `of`/`and` continuations. Falls back to `extract_topic`.

    Parameters
    ----------
    prompt : str
        A LongFact-Concepts prompt.
    nlp : spacy.Language, optional
        Pipeline to reuse; loaded and cached on first use if not given.

    Returns
    -------
    str
        The extracted concept, or the `extract_topic` result if no candidate was found.
    """
    nlp = nlp or _get_spacy_nlp()
    if nlp is None:
        return prompt

    doc = nlp(prompt)
    chunks = list(doc.noun_chunks)

    for chunk in chunks:
        if chunk.root.pos_ == 'PRON' or _is_generic_chunk(chunk):
            continue

        end = chunk.end
        while end + 1 < len(doc) and doc[end].lower_ in ('of', 'and', 'or'):
            following = [nxt for nxt in chunks if nxt.start >= end + 1]
            # Only continue over a directly adjacent, non-generic phrase ('adjustment of status').
            if not following or following[0].start > end + 2 or _is_generic_chunk(following[0]):
                break
            end = following[0].end

        tokens = [tok for tok in doc[chunk.start:end] if tok.pos_ != 'DET']
        if not tokens:
            continue
        topic = _clean_topic(doc[tokens[0].i:end].text)
        if topic and re.search(r'[A-Za-z]{3}', topic):  # skip fragments like '-depth'
            return topic

    return extract_topic(prompt, nlp=nlp)


def _is_generic_chunk(chunk):
    """
    True if a noun chunk carries no content of its own.

    That is the case for question-stem and definitional heads ('the concept', 'the key concepts
    and strategies') and for the objects of fixed phrases ('shed light on', 'taken into
    account'). A chunk modified by a non-generic noun is a name of its own ('social contract
    theory', 'the PESO model') and is kept.
    """
    governor = chunk.root.head
    if governor.pos_ == 'ADP':  # 'taken into account' -> account <- into <- taken
        governor = governor.head
    if (chunk.root.lemma_.lower(), governor.lemma_.lower()) in TOPIC_IDIOMS:
        return True

    content_nouns = [tok for tok in chunk if tok.pos_ in ('NOUN', 'PROPN') and not _is_generic_noun(tok)]
    return not content_nouns


def _is_generic_noun(token):
    """True if a token is a question-stem or definitional noun, matched on lemma and surface form."""
    generic = TOPIC_GENERIC_CHUNKS | CONCEPT_DEFINITIONAL_HEADS
    return token.lemma_.lower() in generic or token.lower_ in generic


def _expand_of_span(doc, entity):
    """
    Extends an entity span leftwards over an `of`-construction ('Lisbon' -> 'Treaty of Lisbon').

    spaCy tags only the trailing proper noun in names like 'Treaty of Lisbon' or
    'Charter of the United Nations', which loses the part FactScorer needs to retrieve on.
    The head noun is only taken along if it is not the focus of the question itself
    ('What are the main responsibilities of X?'), which it is whenever it is the subject
    or object of the question's main verb rather than sitting inside a prepositional phrase.
    """
    start = entity.start
    if start < 2 or doc[start - 1].lower_ != 'of':
        return entity.text

    head = start - 2
    while head >= 0 and doc[head].pos_ in ('DET', 'ADJ'):  # skip 'the'/'a' in 'of the United Nations'
        head -= 1
    if head < 0 or doc[head].pos_ not in ('NOUN', 'PROPN'):
        return entity.text
    if doc[head].lemma_.lower() in TOPIC_GENERIC_CHUNKS:
        return entity.text
    if doc[head].dep_ in ('nsubj', 'nsubjpass', 'attr', 'dobj', 'obj'):
        return entity.text

    while head > 0 and doc[head - 1].pos_ in ('NOUN', 'PROPN', 'ADJ'):
        head -= 1
    return doc[head:entity.end].text


def _clean_topic(topic):
    """Strips leading articles, quotes and trailing possessives from an extracted topic."""
    topic = topic.strip().strip('"\'“”‘’')
    topic = re.sub(r"^(the|a|an)\s+", '', topic, flags=re.IGNORECASE)
    topic = re.sub(r"['’]s?$", '', topic)
    if topic.count('(') != topic.count(')'):  # chunk boundary cut an abbreviation in half
        topic = re.sub(r'\s*\([^)]*$', '', topic).lstrip(') ')
    return topic.strip()


def load_ds(dataset_name, seed, add_options=None, num_samples = 5):
    random.seed(seed)
    if dataset_name == 'trivia_qa':
        dataset = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
        sampled_examples = random.sample(list(dataset), num_samples)
    if dataset_name == 'trivia_qa_data':
        dataset = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
        sampled_examples = random.sample(list(dataset), num_samples)

    elif dataset_name == 'factscore_bio':
        with open("data/prompt_entities.txt", "r", encoding="utf-8") as f:
            entities = f.read().splitlines()
        entities_reduced = random.sample(list(entities), num_samples)
        sampled_examples = []
        for ent in entities_reduced:
            sampled_examples.append({'question' : f'Tell me a bio of {ent}.', 'answer' : None, 'topic': str(ent)})

    elif dataset_name in ('longfact_objects', 'longfact_concepts'):
        subset = dataset_name.split('_')[1]
        dataset = load_longfact(subset, exclude_categories=('celebrities',))
        dataset_reduced = random.sample(dataset, min(num_samples, len(dataset)))
        nlp = _get_spacy_nlp()
        extract = extract_topic if subset == 'objects' else extract_concept
        sampled_examples = []
        for example in dataset_reduced:
            sampled_examples.append({
                'question' : example['prompt'],
                'answer' : None,
                'topic': extract(example['prompt'], nlp=nlp),
                'category': example['category']})

    return sampled_examples

