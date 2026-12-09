"""The texts the NLI-based estimator compares: the question plus the last sentence of
every alternative (:func:`alternative_texts`)."""

import nltk


def last_sentence(text):
    """The last sentence of ``text`` per ``nltk.sent_tokenize``.

    Falls back to the stripped text itself when the tokenizer finds no sentence
    at all -- an empty or whitespace-only alternative, which happens at the
    first step of a generation when no question is prefixed (``question=None``)
    and an alternative decodes to a bare newline or ``▁``. Indexing ``[-1]`` on
    the empty list would raise there; for any non-empty text this is exactly
    ``nltk.sent_tokenize(text)[-1]``.
    """
    sentences = nltk.sent_tokenize(text)
    return sentences[-1] if sentences else text.strip()


def alternative_texts(step, question):
    """Per-alternative NLI texts for one generation step.

    The last sentence of each question-prefixed decoded alternative, prefixed
    with the question again when there is one (what SE has always compared).

    Args:
        step (dict): per-step data from ``utils.subsequences.generate_subsequences``;
            needs ``'alternative_sequence_question_decoded'``.
        question (str | None): prompt prefixed to the compared texts.

    Returns:
        list[str]: one text per alternative, in the step's alternative order.
    """
    texts = [last_sentence(text)
             for text in step['alternative_sequence_question_decoded']]
    if question is not None:
        texts = [question + ' ' + text for text in texts]
    return texts
