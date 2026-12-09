"""The decoding strategies of ``decode_answers.py``, as methods of :class:`DecodingLLM`.

``DecodingLLM`` extends the model wrapper of ``models.llm.LLM`` with
``generate_with_strategy`` and the loops behind it:

* ``_generate_stepwise``  the MBR rules ('mbr', 'mbr_original', 'mbr_attr'), token by
                          token, and the replay pass that gives a baseline per-step
                          records;
* ``_generate_cond_beam`` attribute-conditional beam search ('cond_beam', 'cond_beam_attr');
* ``_generate_sem_beam``  HF beam search re-implemented with the semantic terms on its
                          pruning score ('sem_beam');
* ``_generate_hf``        the ``model.generate`` baselines ('greedy', 'sampling', 'beam',
                          'dola', 'contrastive').

The per-step arithmetic (Bayes risks, H(M | C), branch sets, kernel masks) lives in
``decoding.mbr_decoding``.
"""
import math

import numpy as np
import torch

from models.llm import LLM, valid_len
from decoding.mbr_decoding import (ATTR_BRANCH_MODE, BRANCH_MODES,
                                   CONTRASTIVE_CUSTOM_GENERATE,
                                   DEFAULT_BRANCH_MODE,
                                   DEFAULT_COND_VNE_THRESHOLD,
                                   DEFAULT_CONTRASTIVE_LOW_MEMORY,
                                   DEFAULT_CONTRASTIVE_PENALTY_ALPHA,
                                   DEFAULT_CONTRASTIVE_TOP_K,
                                   DEFAULT_DOLA_LAYERS,
                                   DEFAULT_DOLA_REPETITION_PENALTY,
                                   DEFAULT_ENCODER_PREFIX, DEFAULT_GAMMA,
                                   DEFAULT_KERNEL_PUNCTUATION,
                                   DEFAULT_SEM_BEAM_ACTION_SPACE,
                                   DEFAULT_SEM_BEAM_ENTROPY_THRESHOLD,
                                   DEFAULT_SEM_BEAM_LOGP_WEIGHT,
                                   DEFAULT_SEM_BEAM_ATTR_SELF,
                                   DEFAULT_SEM_BEAM_RISK_KIND,
                                   DEFAULT_SEM_BEAM_RISK_MODE,
                                   DEFAULT_SEM_BEAM_UNCERTAINTY_MODE,
                                   DOLA_CUSTOM_GENERATE,
                                   ENCODER_PREFIXES, SEM_BEAM_ACTION_SPACES,
                                   SEM_BEAM_RISK_KINDS,
                                   attribute_aware_bayes_step,
                                   attribute_conditional_bayes_step,
                                   attribute_conditional_beam_step,
                                   attribute_conditional_vne_step,
                                   contrastive_cache_kwargs, encoder_texts,
                                   kernel_mask_config, mbr_mean_meaning_step,
                                   resolve_contrastive_search,
                                   resolve_dola_layers, resolve_gamma_attribute,
                                   sem_beam_risks, sem_beam_signs,
                                   step_kernel_masks)

# Decoding strategies understood by ``DecodingLLM.generate_with_strategy``:
#   'mbr'            attribute-conditional Bayes-optimal decoding (Section 4.2)
#   'mbr_original'   unconditional MBR against the mean meaning embedding
#   'mbr_attr'       attribute-aware MBR: Eq. 10 divided by the attribute mass it
#                    was taken over
#   'cond_beam'      beam search that branches only where the attribute-conditional
#                    VNE says the meaning is unsettled
#   'cond_beam_attr' the same beam, branching into the alternatives with the
#                    largest attribute-aware risk
#   'sem_beam'       HF beam search re-implemented step for step, recording
#                    its own steps, with the semantic terms on its pruning
#                    score: evade/seek the unsettled slots, prefer the
#                    agreeing/diverse readings of a shared attribute
#   'greedy'         argmax of the token distribution
#   'sampling'       ancestral sampling (temperature + optional nucleus)
#   'beam'           beam search over ``num_beams`` beams
#   'dola'           DoLa: greedy over the final layer's distribution minus an
#                    earlier layer's, run by the authors' own implementation
#   'contrastive'    contrastive search: the top-k token whose hidden state is
#                    least like the ones already emitted, likelihood traded
#                    off against that penalty by ``penalty_alpha``
# The last five are HF's own decoding: ``model.generate`` runs them and the
# sequence it returns is replayed afterwards to record its steps.
DECODING_STRATEGIES = ('mbr', 'mbr_original', 'mbr_attr', 'cond_beam',
                       'cond_beam_attr', 'sem_beam', 'greedy', 'sampling',
                       'beam', 'dola', 'contrastive')

# The strategies decoded token by token by ``_generate_stepwise``.
MBR_STRATEGIES = ('mbr', 'mbr_original', 'mbr_attr')

# The strategies run by ``_generate_cond_beam``.
COND_BEAM_STRATEGIES = ('cond_beam', 'cond_beam_attr')

# The strategies run by ``_generate_sem_beam``.
SEM_BEAM_STRATEGIES = ('sem_beam',)

# Every strategy whose own token choice needs the encoders. 'mbr_original' only
# reads the meaning one; the others need the attribute space as well.
ENCODER_STRATEGIES = ('mbr', 'mbr_original', 'mbr_attr', 'cond_beam',
                      'cond_beam_attr')
ATTRIBUTE_ENCODER_STRATEGIES = ('mbr', 'mbr_attr', 'cond_beam', 'cond_beam_attr')


class DecodingLLM(LLM):
    """:class:`~models.llm.LLM` plus the decoding strategies (see the module docstring)."""

    def _topn_view(self, logits, top_n: int, temperature: float):
        """One step's temperature-scaled distribution and its top-N view.

        Returns
        -------
        probs_full : (V,) tensor   full distribution over the vocabulary
        top_probs  : (N,) tensor   probabilities of the top-N alternatives
        eta        : (N,) ndarray  those probabilities re-normalized over N
        cand_ids   : list of int   the top-N token ids, most probable first
        """
        logits = logits.float()
        if temperature is not None and temperature > 0 and temperature != 1.0:
            logits = logits / temperature
        probs_full = torch.softmax(logits, dim=-1)
        top_probs, top_i = torch.topk(probs_full, top_n)
        eta = (top_probs / top_probs.sum()).cpu().numpy()
        return probs_full, top_probs, eta, top_i.tolist()

    def _candidate_texts(self, gen_ids, cand_ids):
        """The alternatives A = {y_t^j o y_<t}: each candidate appended to the
        committed prefix and decoded. The token-type masks read these; the
        encoders see ``mbr_decoding.encoder_texts`` of them."""
        return [self.tokenizer.decode(gen_ids + [cid], skip_special_tokens=True)
                for cid in cand_ids]

    def _step_masks(self, kernel_masks, gen_ids, cand_ids, cand_texts, s_index):
        """This step's token-type kernel masks, or None when they are off.

        The same view the post-hoc pipeline types a stored step from: the raw
        token pieces of the candidates (markers intact), their decoded texts,
        the decoded prefix and the step index. See ``step_kernel_masks``.
        """
        if kernel_masks is None:
            return None
        return step_kernel_masks(
            kernel_masks, self.tokenizer.convert_ids_to_tokens(cand_ids),
            decoded=cand_texts,
            prefix=self.tokenizer.decode(gen_ids, skip_special_tokens=True),
            s_index=s_index)

    def generate_with_strategy(self, prompt: str, strategy: str = 'mbr',
                               embed_meaning=None, embed_attribute=None,
                               top_n: int = 10, temperature: float = 1.0,
                               max_new_tokens: int = 200,
                               stop_at_newline: bool = False,
                               keep_alternatives: bool = False,
                               top_p: float = None, num_beams: int = 4,
                               length_penalty: float = 1.0,
                               mbr_entropy_threshold: float = 0.8,
                               mbr_gamma: float = DEFAULT_GAMMA,
                               mbr_gamma_attribute=None,
                               cond_beam_vne_threshold: float = DEFAULT_COND_VNE_THRESHOLD,
                               cond_beam_distance_threshold: float = None,
                               cond_beam_max_branch: int = None,
                               cond_beam_keep_argmax: bool = True,
                               cond_beam_risk_weight: float = 0.0,
                               cond_beam_branch_mode: str = DEFAULT_BRANCH_MODE,
                               record_risk: bool = False,
                               kernel_masks: dict = None,
                               question: str = None,
                               encoder_prefix: str = DEFAULT_ENCODER_PREFIX,
                               mbr_attr_weighted: bool = True,
                               sem_beam_uncertainty_weight: float = 0.0,
                               sem_beam_rerank_weight: float = 0.0,
                               sem_beam_entropy_threshold: float = DEFAULT_SEM_BEAM_ENTROPY_THRESHOLD,
                               sem_beam_uncertainty_mode: str = DEFAULT_SEM_BEAM_UNCERTAINTY_MODE,
                               sem_beam_risk_weight: float = 0.0,
                               sem_beam_risk_mode: str = DEFAULT_SEM_BEAM_RISK_MODE,
                               sem_beam_risk_kind: str = DEFAULT_SEM_BEAM_RISK_KIND,
                               sem_beam_attr_self: bool = DEFAULT_SEM_BEAM_ATTR_SELF,
                               sem_beam_action_space: str = DEFAULT_SEM_BEAM_ACTION_SPACE,
                               sem_beam_logp_weight: float = DEFAULT_SEM_BEAM_LOGP_WEIGHT,
                               uniform_eta: bool = False,
                               dola_layers=DEFAULT_DOLA_LAYERS,
                               dola_repetition_penalty: float = DEFAULT_DOLA_REPETITION_PENALTY,
                               dola_custom_generate: str = DOLA_CUSTOM_GENERATE,
                               contrastive_penalty_alpha: float = DEFAULT_CONTRASTIVE_PENALTY_ALPHA,
                               contrastive_top_k: int = DEFAULT_CONTRASTIVE_TOP_K,
                               contrastive_custom_generate: str = CONTRASTIVE_CUSTOM_GENERATE,
                               contrastive_low_memory: bool = DEFAULT_CONTRASTIVE_LOW_MEMORY):
        """
        Generates one answer under the requested decoding strategy.

        All strategies return the same four values, so a run can be swapped
        from one to another without touching anything downstream. What
        differs is how the emitted token is picked at each step -- and, for
        the baselines, whether there are per-step records at all (see below).

        - 'mbr'          attribute-conditional Bayes-optimal decoding, the rule
                         of Section 4.2: the alternative minimizing the
                         empirical Bayes risk R_j = sum_i eta_i [K_C]_ji
                         (1 - [K_M]_ji) (see :meth:`generate_with_mbr`).
        - 'mbr_original' unconditional MBR: the same risk with the attribute gate
                         dropped, i.e. the candidate closest to the mean
                         meaning embedding (``mbr_mean_meaning_step``).
        - 'mbr_attr'     attribute-aware MBR: Eq. 10 divided by the attribute mass
                         it was taken over, R_j = sum_{i != j} w_i [K_C]_ji
                         (1 - [K_M]_ji) / sum_{i != j} w_i [K_C]_ji with
                         w = eta (or uniform, ``mbr_attr_weighted=False``):
                         the mean meaning distance to the alternatives that
                         share j's attribute, +inf where none does
                         (``attribute_aware_bayes_step``).
        - 'cond_beam'    attribute-conditional beam search: a beam search whose
                         width is spent where it can help. A step only branches
                         when the attribute-conditional VNE H(M | C) over its
                         alternatives exceeds ``cond_beam_vne_threshold`` --
                         the belief has settled on an attribute but not on the
                         meaning -- and it branches into the most probable
                         alternative plus a set ``cond_beam_branch_mode``
                         picks: the alternatives whose total meaning distance
                         d_j is below ``cond_beam_distance_threshold``
                         ('central', so the extra beams go to consensus
                         continuations and not to the tail), or the most
                         attribute-conditionally dispersed ones ('diverse', so
                         they go to the disagreements about a settled attribute).
                         Everywhere else it emits the most probable token and
                         stays as narrow as it was
                         (``attribute_conditional_beam_step``).
        - 'cond_beam_attr' 'cond_beam' with the attribute-aware risk of
                         'mbr_attr' throughout: the branch set is the top
                         ``cond_beam_max_branch`` alternatives by that risk
                         (the most disputed readings of a shared attribute,
                         ``ATTR_BRANCH_MODE``), and the risk penalty and the
                         'bayes_risk' / 'min_bayes_risk' records read it too.
                         The gate, ``cond_beam_keep_argmax``,
                         ``cond_beam_distance_threshold`` (a floor, as under
                         'diverse') and the pruning score are cond_beam's;
                         ``cond_beam_branch_mode`` is ignored.
        - 'sem_beam'     beam search over ``num_beams`` beams, run by this
                         class instead of ``model.generate`` but step for step
                         the algorithm 'beam' gets from it -- every hypothesis
                         expanded over the full vocabulary at every step, so at
                         the default weights it returns the same answer -- with
                         the winning hypothesis's steps recorded as it decodes.
                         What the semantic quantities steer here is the
                         *pruning* score and not the branch set:
                         ``sem_beam_uncertainty_weight`` prices a hypothesis by
                         the H(M | C) of the slot it stands at
                         ('evade' / 'seek') and ``sem_beam_risk_weight`` prices
                         each token by its Bayes risk ('agree' / 'diverse').
                         See :meth:`_generate_sem_beam`.
        - 'greedy'       the most probable token.
        - 'sampling'     ancestral sampling from the temperature-scaled
                         distribution, restricted to the ``top_p`` nucleus
                         and ``top_k``.
        - 'beam'         beam search over ``num_beams`` beams.
        - 'dola'         DoLa (Chuang et al., ICLR 2024): greedy over the
                         final layer's log-softmax minus that of an earlier
                         layer, chosen per step as the one the final layer
                         departs from most. The factuality baseline that
                         needs neither a second model nor retrieval.
                         ``dola_layers`` selects the candidate earlier layers
                         and ``dola_repetition_penalty`` is the penalty the
                         method comes with; the decoding itself is the
                         authors' own code, run from the ``custom_generate``
                         repo ``dola_custom_generate`` names.
        - 'contrastive'  contrastive search (Su et al., NeurIPS 2022): of the
                         model's ``contrastive_top_k`` most probable tokens,
                         the one maximizing (1 - alpha) p(y) - alpha *
                         max_{j<t} cos(h_y, h_j), with alpha =
                         ``contrastive_penalty_alpha``. Likelihood traded off
                         against how much a candidate's hidden state repeats
                         the answer so far -- greedy's degeneration fix, and
                         a deterministic one. Also the reference
                         implementation, from its own ``custom_generate``
                         repo.

        The five baselines are decoding ``model.generate`` already knows how
        to run, so the library runs them instead of this class
        re-implementing them: whatever it does about caching, stopping
        criteria and logits processing is what they get, and for 'dola' and
        'contrastive' the rule itself comes from the reference implementation
        rather than from here. They are reference answers, so by default that is
        all that happens and ``step_samples`` comes back empty -- the text is
        the point. Asking for ``record_risk`` or ``keep_alternatives`` adds a
        second pass that replays the answer token by token and rebuilds the
        same per-step view the MBR rules record while they decode; those two
        stay incremental either way, because their choice depends on the
        alternatives at the step.

        Parameters
        ----------
        prompt : str
            Input prompt; formatted with the same chat template as predict().
        strategy : str
            One of ``DECODING_STRATEGIES``.
        embed_meaning, embed_attribute : callable, optional
            ``texts -> (N, d)`` encoders over the alternative sub-sequences.
            'mbr' needs both, 'mbr_original' only ``embed_meaning``; the
            other strategies need neither unless ``record_risk`` is set.
        top_n : int, optional
            Number of alternatives recorded per step (the N of Section
            4.1/4.2, and the candidate set the MBR rules choose from).
        temperature : float, optional
            Applied to the logits before the top-N re-normalization eta and
            before sampling.
        max_new_tokens : int, optional
            Hard cap on generated tokens. Default 200.
        stop_at_newline : bool, optional
            Treat newline-containing tokens as additional EOS ids, matching
            ``generate_with_topk``. Default False.
        keep_alternatives : bool, optional
            If True, each step additionally stores the candidate ids, texts
            and per-alternative risks -- useful for inspection, heavy for
            long runs. On a baseline this is also what makes it record steps
            at all, at the cost of the replay pass.
        top_p : float, optional
            Nucleus mass passed to ``model.generate`` for 'sampling'. None
            (default) samples from the full distribution.
        num_beams, length_penalty : optional
            Beam search settings, ignored by the other strategies.
        mbr_entropy_threshold : float, optional
            Steps whose normalized entropy is at or below this value skip the
            encoders and emit the argmax, since a near-deterministic belief
            has nothing for the MBR rule to arbitrate. Default 0.8.
        mbr_gamma : float or None, optional
            RBF bandwidth of the kernels K_M and K_C the risk is built from;
            None selects the cosine kernel instead. Also applies to the risk
            measured under ``record_risk``, and to every kernel 'cond_beam'
            reads. Default ``DEFAULT_GAMMA``.
        mbr_gamma_attribute : float, 'cos' or None, optional
            The attribute kernel K_C's own width, wherever K_C is read: the risk
            of 'mbr', 'mbr_attr' and ``record_risk``, and the H(M | C) gate,
            the 'diverse' / 'attr' branch set and the risk penalty of
            'cond_beam' / 'cond_beam_attr'. 'cos'
            selects the cosine kernel, a positive number an RBF of that width.
            None (default) ties K_C to ``mbr_gamma``, which is every run before
            this existed. 'mbr_original' has no attribute kernel and ignores it.
        cond_beam_vne_threshold : float, optional
            'cond_beam' / 'cond_beam_attr': branch a beam where H(M | C)
            exceeds this. Default ``DEFAULT_COND_VNE_THRESHOLD``.
        cond_beam_distance_threshold : float or None, optional
            'cond_beam' / 'cond_beam_attr': absolute cutoff on the total
            meaning distance d_j = sum_{i != j} (1 - [K_M]_ji) an alternative
            may have and still get a beam of its own -- the most probable
            alternative gets one regardless. None (default) uses each step's
            own mean d_j, which is the portable reading -- d_j is a sum over
            ``top_n - 1`` terms, so an absolute number does not survive a
            change of ``top_n``, ``mbr_gamma`` or encoder. Under 'diverse' and
            'cond_beam_attr' it is a floor on the ranked quantity instead, and
            None means no cutoff.
        cond_beam_max_branch : int or None, optional
            'cond_beam' / 'cond_beam_attr': cap on successors per beam per
            step, the argmax first and then the alternatives the branch rule
            ranks highest -- the most central under 'central', the most
            dispersed under 'diverse', the largest attribute-aware risk under
            'cond_beam_attr' -- where it is also the B of "the top-B". The
            argmax counts against the cap, so 1 means no branching at all.
            None (default) means ``num_beams``.
        cond_beam_keep_argmax : bool, optional
            'cond_beam' / 'cond_beam_attr': give the most probable
            alternative a beam whether or not the branch rule selected it, so
            branching adds to the greedy continuation rather than replacing
            it. Default True. Off,
            the branch set is the branch rule's own choice alone and the
            search need not contain the greedy path -- see
            ``attribute_conditional_beam_step``.
        cond_beam_branch_mode : str, optional
            'cond_beam' only: how the branch set is built once the gate has
            opened. 'central' (default) branches into the meaning consensus --
            the alternatives with the smallest total meaning distance d_j.
            'diverse' branches into the top ``cond_beam_max_branch``
            alternatives by attribute-conditional dispersion
            d_j = sum_{i != j} [K_C]_ji (1 - [K_M]_ji) instead: the ones that
            make the belief's attribute and mean something else by it. The gate and
            the pruning score are the same in both, so the pair isolates what
            the branch set is worth.
        cond_beam_risk_weight : float, optional
            'cond_beam' / 'cond_beam_attr': lambda in the pruning score
            ``sum log p - lambda sum R_j``, which charges each emitted token
            the Eq. 10 attribute-conditional Bayes risk it was chosen at -- the
            attribute-aware risk under 'cond_beam_attr'. 0.0 (default) prunes
            on log-probability alone, exactly as before. Raising it lets a
            meaning-central alternative survive pruning instead of merely
            being offered to it.
        record_risk : bool, optional
            Compute the attribute-conditional Bayes risk at every step of a
            *non-MBR* strategy without letting it influence the choice, so
            the baselines carry a comparable uncertainty trajectory. The
            recorded value is min_j R_j, a property of the belief and not of
            the token the baseline went on to emit. Needs both encoders, and
            costs the replay pass plus two encoder passes per step; off, a
            baseline is one ``model.generate`` call and nothing else.
        kernel_masks : dict or None, optional
            ``mbr_decoding.kernel_mask_config``: switch the post-hoc token-type
            masks on for every kernel K_M / K_C a strategy reads -- the Eq. 10
            risk of both MBR rules and of ``record_risk``, and the gate, the
            branch set and the risk penalty of 'cond_beam'. Per step the
            top-N candidates are typed off their token pieces exactly as the
            post-hoc pipeline types a stored step (numbers, punctuation,
            function words, optionally the type gate and the name rule), and
            ``apply_token_type_masks`` writes the rules into the kernels
            before anything is computed from them. The dict's 'punctuation'
            ('low' by default, 'high' as post-hoc) sets what a punctuation
            pair gets in both kernels. A function-word
            alternative is then never emitted by an MBR rule nor promoted
            into a branch set (its masked row is a constant, not a
            measurement -- see ``mbr_decoding.selectable``); it still enters
            the other alternatives' risks, and the gate H(M | C), with its
            masked similarity. None (default) leaves the kernels to the
            encoders.
        question : str, optional
            The raw question (not the chat prompt), prepended to every encoder
            text under ``encoder_prefix='sentence'`` as the post-hoc UQ does.
        encoder_prefix : str, optional
            What the meaning and attribute encoders are given per alternative,
            wherever a strategy embeds them (both MBR rules, 'cond_beam',
            ``record_risk``): 'sentence' (default) is the post-hoc UQ view,
            ``question + ' '`` + the last sentence of prefix + candidate;
            'full' is the whole decoded answer so far plus the candidate, with
            no question, as every run before this option. The token-type masks
            read the full decoded texts either way. See
            ``mbr_decoding.encoder_texts``.
        mbr_attr_weighted : bool, optional
            'mbr_attr' and 'cond_beam_attr' only: weight the other
            alternatives of the attribute-aware risk by eta (default), or
            uniformly when False. Ties are broken by eta either way.
        sem_beam_uncertainty_weight : float, optional
            'sem_beam' only: lambda in the pruning score
            S = sum_t [log p(y_t) +- lambda H(M | C)_t], the price a
            *hypothesis* pays for standing at an unsettled fact slot -- every
            child of it pays the same. 0.0 (default) is the plain likelihood
            beam. The branch set is HF's either way; only the pruning changes.
        sem_beam_uncertainty_mode : str, optional
            'sem_beam' only: which way that term goes. 'evade' (default)
            subtracts it, so the search avoids the unsettled slots -- every run
            before this option; 'seek' adds it, so the search walks toward
            them. See ``SEM_BEAM_UNCERTAINTY_MODES``.
        sem_beam_risk_weight : float, optional
            'sem_beam' only: rho, adding +- rho * R_t(y_t) to the same score --
            the attribute-conditional Bayes risk of the alternative each *token*
            is, so unlike lambda it separates one continuation of a hypothesis
            from another. 0.0 (default) leaves the score to lambda. A token
            outside the step's top-N view is charged the belief's expected risk
            (``mbr_decoding.sem_beam_risks``).
        sem_beam_risk_mode : str, optional
            'sem_beam' only: which way the risk term goes. 'agree' (default)
            subtracts it, so the meaning consensus wins -- the sign
            ``cond_beam_risk_weight`` uses; 'diverse' adds it, so the readings
            that dispute a shared attribute win. See ``SEM_BEAM_RISK_MODES``.
        sem_beam_risk_kind : str, optional
            'sem_beam' only: which risk that term charges. 'cond' (default) is
            Eq. 10, 'attr' the attribute-normalized risk of 'mbr_attr', whose +inf
            (no other alternative shares the attribute) is charged the belief's
            expected risk, 'joint' one minus the expected joint-kernel
            similarity, 1 - sum_i eta_i K_M[j,i] K_C[j,i] (Eq. 10 plus the mass
            that does not make j's attribute). ``mbr_attr_weighted`` applies to
            'attr'.
        sem_beam_attr_self : bool, optional
            'sem_beam' under ``sem_beam_risk_kind='attr'`` only: keep the
            candidate itself in both sums of its risk (default), which drops
            an off-attribute alternative's risk to ~0 and lowers a likely one's;
            False is the 'mbr_attr' risk as it is. See
            ``mbr_decoding.attribute_aware_risks``.
        uniform_eta : bool, optional
            Turn the probability weighting off in every semantic measurement
            this call makes: H(M | C), the Bayes risk R and the neutral value
            R_bar then weight a step's N alternatives 1/N each instead of
            eta_i (the post-hoc ``--use_uniform``, at decoding time). It is
            the control that says how much of a semantic term is semantics and
            how much is the belief it was weighted by -- an eta-weighted
            dispersion at a peaked step is small because eta is peaked, not
            because the alternatives agree. log p is untouched (it is the
            likelihood term, not a measurement), and so are the entropy gates
            and the eta tie-breaks: those read the model's belief, which this
            does not change. Default False.
        sem_beam_logp_weight : float, optional
            'sem_beam' only: w_p on the log-probability term of the same
            pruning score. 1.0 (default) leaves it in nats, which is what
            lambda and rho are priced against; 0.0 drops it, so the score is
            purely semantic. At 0.0 the run needs ``sem_beam_risk_weight`` and
            ``sem_beam_action_space='topn'``, or nothing distinguishes a
            hypothesis's continuations -- both are refused up front.
        sem_beam_action_space : str, optional
            'sem_beam' only: what the search ranks at each step. 'vocab'
            (default) is HF's beam search, every hypothesis expanded over the
            whole vocabulary -- which is what makes an unguided run
            token-identical to 'beam', and what leaves some candidates with no
            R_i of their own. 'topn' ranks only each hypothesis's own top-N
            alternatives, the sample-restricted action space the risk is
            defined over, so every candidate carries a measured R_i and nothing
            is imputed. A property of the run and not of the weights: switch it
            on for every cell of a comparison or none. See
            ``SEM_BEAM_ACTION_SPACES``.
        sem_beam_rerank_weight : float, optional
            'sem_beam' only: subtract this times mean_t H(M | C) from the
            finished hypotheses' length-normalized scores before the winner is
            picked -- the re-rank weight, not ``sem_beam_risk_weight``. 0.0
            (default) keeps the search's own order.
        sem_beam_entropy_threshold : float, optional
            'sem_beam' only: hypotheses whose top-N entropy is at or below
            this are charged nothing and skip the encoders, H(M | C) being
            bounded by that entropy. Default
            ``DEFAULT_SEM_BEAM_ENTROPY_THRESHOLD``. Every weight at 0.0 means
            nothing is measured at all.
        dola_layers : str or sequence of int, optional
            'dola' only: the earlier layers the final one is contrasted
            against -- 'low' (default here, the lower half; what the paper and
            the HF repo recommend for long-answer generation), 'high' (the
            upper half, for short-answer QA) or explicit indices, as a list or
            a comma-separated string. See ``DOLA_LAYER_MODES``.
        dola_repetition_penalty : float, optional
            'dola' only: the repetition penalty the method comes with;
            ``DEFAULT_DOLA_REPETITION_PENALTY`` (1.2) by default, which is
            what the reference implementation asks for. 1.0 turns it off and
            leaves the layer contrast as the only difference from 'greedy'.
        dola_custom_generate : str, optional
            'dola' only: the ``custom_generate`` repo the decoding itself
            comes from -- ``DOLA_CUSTOM_GENERATE`` by default, or a local
            directory laid out the same way, for a node with no outbound
            network. It is remote code either way and runs under
            ``trust_remote_code=True``.
        contrastive_penalty_alpha : float, optional
            'contrastive' only: alpha, how much of the score is the
            degeneration penalty rather than the likelihood. Default
            ``DEFAULT_CONTRASTIVE_PENALTY_ALPHA`` (0.6). Must be > 0 --
            ``generate`` runs plain greedy search at 0 without saying so.
        contrastive_top_k : int, optional
            'contrastive' only: k, how many of the most probable tokens the
            penalty ranks, one forward pass each per step. Default
            ``DEFAULT_CONTRASTIVE_TOP_K`` (4), and unrelated to ``top_n``,
            which is the post-hoc view these runs record. Must be > 1, for the
            same reason.
        contrastive_custom_generate : str, optional
            'contrastive' only: the ``custom_generate`` repo the rule comes
            from, as ``dola_custom_generate`` is for DoLa.
        contrastive_low_memory : bool, optional
            'contrastive' only: expand the k candidates one at a time instead
            of as a single batch of k (``low_memory`` in ``generate``). The
            batched form is a forward pass of batch k over a KV cache
            replicated k times, which makes this the memory-hungriest baseline
            here; sequential runs k passes of batch 1 and crops the cache back
            after each. The tokens are identical either way -- this buys memory
            with wall-clock and nothing else. Default
            ``DEFAULT_CONTRASTIVE_LOW_MEMORY`` (False, batched).

        Returns
        -------
        generated_text : str
        step_samples : list of dict
        gen_ids : list of int
        gen_ids_decoded : list of str

        See :meth:`generate_with_mbr` for the per-step fields.
        """
        if strategy not in DECODING_STRATEGIES:
            raise ValueError(f'Unknown decoding strategy {strategy!r}; '
                             f'expected one of {DECODING_STRATEGIES}.')
        if embed_meaning is None and (strategy in ENCODER_STRATEGIES or record_risk):
            raise ValueError(f'strategy={strategy!r} (record_risk={record_risk}) '
                             'needs a meaning encoder.')
        if embed_attribute is None and (strategy in ATTRIBUTE_ENCODER_STRATEGIES or record_risk):
            raise ValueError(f'strategy={strategy!r} (record_risk={record_risk}) '
                             'needs an attribute encoder.')
        if cond_beam_branch_mode not in BRANCH_MODES:
            # Checked here rather than only in the step function, so a typo in
            # a sweep fails before the model is asked for its first token.
            raise ValueError(f'Unknown cond_beam_branch_mode '
                             f'{cond_beam_branch_mode!r}; expected one of '
                             f'{BRANCH_MODES}.')
        # Resolved once up front, so a bad attribute width fails before the first
        # token rather than at the first open gate.
        resolve_gamma_attribute(mbr_gamma, mbr_gamma_attribute)
        if strategy == 'dola':
            # Same reason, and more so here: the Hub implementation reaches its
            # own check only once the model has loaded and a prompt is being
            # decoded, and a missing selection gets there as a bare assert.
            resolve_dola_layers(dola_layers)
        if strategy == 'contrastive':
            # Here the failure is quieter still: a setting outside the routing
            # conditions does not raise anywhere, it just decodes greedily.
            resolve_contrastive_search(contrastive_penalty_alpha,
                                       contrastive_top_k)
        if encoder_prefix not in ENCODER_PREFIXES:
            raise ValueError(f'Unknown encoder_prefix {encoder_prefix!r}; '
                             f'expected one of {ENCODER_PREFIXES}.')
        if kernel_masks is not None:
            # Re-validated through the constructor, so a hand-built dict with a
            # misspelt mode fails here and not at the first open gate.
            kernel_masks = kernel_mask_config(
                punctuation=kernel_masks.get('punctuation') or DEFAULT_KERNEL_PUNCTUATION,
                **{k: kernel_masks.get(k)
                   for k in ('function_mode', 'type_gate', 'name_mask')})

        common = dict(embed_meaning=embed_meaning, embed_attribute=embed_attribute,
                      top_n=top_n, temperature=temperature,
                      max_new_tokens=max_new_tokens,
                      stop_at_newline=stop_at_newline,
                      keep_alternatives=keep_alternatives,
                      mbr_gamma=mbr_gamma, mbr_gamma_attribute=mbr_gamma_attribute,
                      record_risk=record_risk, kernel_masks=kernel_masks,
                      question=question, encoder_prefix=encoder_prefix,
                      uniform_eta=uniform_eta)
        if strategy in MBR_STRATEGIES:
            return self._generate_stepwise(
                prompt, strategy=strategy,
                mbr_entropy_threshold=mbr_entropy_threshold,
                mbr_attr_weighted=mbr_attr_weighted, **common)
        if strategy in COND_BEAM_STRATEGIES:
            return self._generate_cond_beam(
                prompt, strategy=strategy, mbr_attr_weighted=mbr_attr_weighted,
                num_beams=num_beams, length_penalty=length_penalty,
                mbr_entropy_threshold=mbr_entropy_threshold,
                cond_beam_vne_threshold=cond_beam_vne_threshold,
                cond_beam_distance_threshold=cond_beam_distance_threshold,
                cond_beam_max_branch=cond_beam_max_branch,
                cond_beam_keep_argmax=cond_beam_keep_argmax,
                cond_beam_risk_weight=cond_beam_risk_weight,
                cond_beam_branch_mode=cond_beam_branch_mode, **common)
        if strategy in SEM_BEAM_STRATEGIES:
            return self._generate_sem_beam(
                prompt, num_beams=num_beams, length_penalty=length_penalty,
                sem_beam_uncertainty_weight=sem_beam_uncertainty_weight,
                sem_beam_uncertainty_mode=sem_beam_uncertainty_mode,
                sem_beam_risk_weight=sem_beam_risk_weight,
                sem_beam_risk_mode=sem_beam_risk_mode,
                sem_beam_risk_kind=sem_beam_risk_kind,
                sem_beam_attr_self=sem_beam_attr_self,
                sem_beam_action_space=sem_beam_action_space,
                sem_beam_logp_weight=sem_beam_logp_weight,
                sem_beam_rerank_weight=sem_beam_rerank_weight,
                sem_beam_entropy_threshold=sem_beam_entropy_threshold,
                mbr_attr_weighted=mbr_attr_weighted, **common)
        return self._generate_hf(prompt, strategy=strategy, top_p=top_p,
                                 num_beams=num_beams,
                                 length_penalty=length_penalty,
                                 dola_layers=dola_layers,
                                 dola_repetition_penalty=dola_repetition_penalty,
                                 dola_custom_generate=dola_custom_generate,
                                 contrastive_penalty_alpha=contrastive_penalty_alpha,
                                 contrastive_top_k=contrastive_top_k,
                                 contrastive_custom_generate=contrastive_custom_generate,
                                 contrastive_low_memory=contrastive_low_memory,
                                 **common)

    def _generate_stepwise(self, prompt: str, strategy: str, embed_meaning,
                           embed_attribute, top_n: int, temperature: float,
                           max_new_tokens: int, stop_at_newline: bool,
                           keep_alternatives: bool, record_risk: bool,
                           mbr_gamma: float = DEFAULT_GAMMA,
                           mbr_entropy_threshold: float = 0.8,
                           forced_ids=None, kernel_masks: dict = None,
                           mbr_gamma_attribute=None, question: str = None,
                           encoder_prefix: str = DEFAULT_ENCODER_PREFIX,
                           mbr_attr_weighted: bool = True,
                           uniform_eta: bool = False):
        """Token-by-token decoding loop of the MBR rules.

        With ``forced_ids`` the loop emits that sequence instead of choosing,
        which is how the baselines -- whose answer is only known once
        ``model.generate`` returns -- get the same per-step records as the
        strategies that decode incrementally.

        A step the entropy gate keeps shut records risk 0.0 under every rule.
        For Eq. 10 that is what a peaked eta gives anyway. For 'mbr_attr' it
        only means "not measured": the normalized risk has no reason to be
        small there.
        """
        encoded = self._encode_chat(prompt)
        eos_ids = set(self.eos_token_ids(stop_at_newline))
        vocab_entropy_norm = None

        gen_ids, step_samples = [], []
        past, next_input = None, encoded['input_ids']
        n_steps = len(forced_ids) if forced_ids is not None else max_new_tokens

        for t in range(n_steps):
            with torch.no_grad():
                out = self.model(input_ids=next_input,
                                 past_key_values=past, use_cache=True)
            past = out.past_key_values
            probs_full, top_probs, eta, cand_ids = self._topn_view(
                out.logits[0, -1], top_n, temperature)

            uses_encoders = strategy in MBR_STRATEGIES or record_risk
            cand_texts = (self._candidate_texts(gen_ids, cand_ids)
                          if uses_encoders or keep_alternatives else None)

            risk, cand_risks = None, None

            if forced_ids is not None:
                chosen = forced_ids[t]
                chosen_idx = cand_ids.index(chosen) if chosen in cand_ids else None
            else:
                if vocab_entropy_norm is None:
                    vocab_entropy_norm = math.log(max(probs_full.shape[-1], 2))
                #entropy = float(torch.special.entr(probs_full).sum(dim=-1))
                #entropy /= vocab_entropy_norm
                entropy = float(torch.special.entr(torch.as_tensor(eta)).sum(dim=-1)) / math.log(max(len(eta), 2))

                if entropy > mbr_entropy_threshold:
                    enc_texts = encoder_texts(cand_texts, question, encoder_prefix)
                    M = np.asarray(embed_meaning(enc_texts))
                    masks = self._step_masks(kernel_masks, gen_ids, cand_ids,
                                             cand_texts, t)
                    if strategy == 'mbr':
                        C = np.asarray(embed_attribute(enc_texts))
                        res = attribute_conditional_bayes_step(M, C, probs=eta,
                                                           gamma=mbr_gamma,
                                                           masks=masks,
                                                           gamma_attribute=mbr_gamma_attribute,
                                                           uniform_eta=uniform_eta)
                    elif strategy == 'mbr_attr':
                        C = np.asarray(embed_attribute(enc_texts))
                        res = attribute_aware_bayes_step(M, C, probs=eta,
                                                         gamma=mbr_gamma,
                                                         masks=masks,
                                                         gamma_attribute=mbr_gamma_attribute,
                                                         weighted=mbr_attr_weighted,
                                                         uniform_eta=uniform_eta)
                    else:
                        res = mbr_mean_meaning_step(M, probs=eta, gamma=mbr_gamma,
                                                    masks=masks,
                                                    uniform_eta=uniform_eta)
                    chosen_idx = res['chosen_idx']
                    risk, cand_risks = res['risk'], res['risks']
                else:
                    # Near-deterministic belief: nothing for MBR to arbitrate.
                    # Eq. 10 would return ~0 here anyway -- a peaked eta puts
                    # the mass on the self-term, which vanishes.
                    chosen_idx = int(torch.argmax(top_probs).item())
                    risk = 0.0
                chosen = cand_ids[chosen_idx]

            if record_risk and strategy not in MBR_STRATEGIES:
                # Measured, not acted on: the baseline keeps its own choice.
                enc_texts = encoder_texts(cand_texts, question, encoder_prefix)
                res = attribute_conditional_bayes_step(
                    np.asarray(embed_meaning(enc_texts)),
                    np.asarray(embed_attribute(enc_texts)), probs=eta,
                    gamma=mbr_gamma, gamma_attribute=mbr_gamma_attribute,
                    uniform_eta=uniform_eta,
                    masks=self._step_masks(kernel_masks, gen_ids, cand_ids,
                                           cand_texts, t))
                risk, cand_risks = res['risk'], res['risks']

            gen_ids.append(chosen)
            # No prefix fields here: step t's committed sequence is
            # gen_ids[:t + 1] and its prefix gen_ids[:t], both recoverable from
            # the gen_ids stored once per record. Keeping a copy per step cost
            # ~90% of the generations file and grew with the square of the
            # answer length (~3.4 MB/answer at max_new_tokens=1024).
            step = {'probs': eta,
                    'risk': risk,
                    'chosen_idx': chosen_idx,
                    'chosen_id': chosen}
            if keep_alternatives:
                step.update({'candidate_ids': cand_ids,
                             'candidate_texts': cand_texts,
                             'encoder_texts': encoder_texts(cand_texts, question,
                                                            encoder_prefix),
                             'risks': cand_risks})
            step_samples.append(step)

            if chosen in eos_ids:
                break
            next_input = torch.tensor([[chosen]], device=self.model.device)

        gen_ids_decoded = self.tokenizer.convert_ids_to_tokens(gen_ids)
        generated_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        return generated_text, step_samples, gen_ids, gen_ids_decoded

    def _generate_cond_beam(self, prompt: str, embed_meaning, embed_attribute,
                            top_n: int, temperature: float,
                            max_new_tokens: int, stop_at_newline: bool,
                            keep_alternatives: bool, record_risk: bool,
                            mbr_gamma: float = DEFAULT_GAMMA,
                            mbr_entropy_threshold: float = 0.8,
                            num_beams: int = 4, length_penalty: float = 1.0,
                            cond_beam_vne_threshold: float = DEFAULT_COND_VNE_THRESHOLD,
                            cond_beam_distance_threshold: float = None,
                            cond_beam_max_branch: int = None,
                            cond_beam_keep_argmax: bool = True,
                            cond_beam_risk_weight: float = 0.0,
                            cond_beam_branch_mode: str = DEFAULT_BRANCH_MODE,
                            kernel_masks: dict = None,
                            mbr_gamma_attribute=None, question: str = None,
                            encoder_prefix: str = DEFAULT_ENCODER_PREFIX,
                            strategy: str = 'cond_beam',
                            mbr_attr_weighted: bool = True,
                            uniform_eta: bool = False):
        """Beam search whose branching is gated on the attribute-conditional VNE.

        Plain beam search branches every hypothesis at every step and lets the
        sequence score sort it out, which on a long-form answer mostly buys
        re-orderings of the same sentence. This one asks first whether the step
        is worth a beam. At each step, for each live hypothesis, the top-N
        alternatives are embedded in the meaning and attribute spaces and
        ``attribute_conditional_beam_step`` returns the successors: the whole
        alternative set is collapsed to the argmax unless H(M | C) exceeds
        ``cond_beam_vne_threshold``, and even then only the alternatives
        ``cond_beam_branch_mode`` selects survive. So the width is spent on the
        steps where the belief has committed to an attribute and is still undecided
        about its meaning.

        Which alternatives that width goes to is the second choice, and the two
        settings are opposite readings of the same kernels. ``'central'`` (the
        default) keeps the alternatives whose total meaning distance d_j clears
        ``cond_beam_distance_threshold``, so the extra beams go to that attribute's
        consensus continuations. ``'diverse'`` keeps the top
        ``cond_beam_max_branch`` by the attribute-conditional dispersion
        d_j = sum_{i != j} [K_C]_ji (1 - [K_M]_ji) -- Eq. 10's own summand,
        unweighted -- so the extra beams go to the alternatives that make the
        belief's attribute and mean something else by it: a branch set that is
        maximally diverse in meaning while still being about the same thing.
        The attribute gate is what keeps that from collapsing into "branch into the
        tail", since an alternative about something else has [K_C]_ji ~ 0 and
        ranks low however far its meaning sits.

        The two share everything else -- the same gate decides *whether* to
        branch, the same score below decides what survives -- so switching the
        mode isolates the branch set's contribution and nothing else.

        ``strategy='cond_beam_attr'`` replaces both readings with a third and
        ignores ``cond_beam_branch_mode``. The branch set is the top
        ``cond_beam_max_branch`` alternatives by the attribute-aware risk
        (``mbr_decoding.attribute_aware_risks``, weighted by eta unless
        ``mbr_attr_weighted`` is off), largest first, i.e. the most disputed
        readings of an attribute the other alternatives share. The same risk
        replaces Eq. 10 as R_j below, in the penalty and in the
        'bayes_risk' / 'min_bayes_risk' records. It is +inf for an
        alternative no other one shares an attribute with: such an alternative is
        never ranked into the branch set, and if it reaches the pool through
        the argmax slot under a non-zero lambda its score becomes -inf, so it
        survives only when nothing finite does.

        Two consequences worth naming, because they are what make this cheaper
        than ``num_beams``-wide search: most steps produce one successor per
        hypothesis, so the beam only widens where the gate opens; and a step
        whose top-N entropy is at or below ``mbr_entropy_threshold`` never
        reaches the encoders at all -- a near-deterministic belief has no
        dispersion for either kernel to measure, and skipping it is what keeps
        the encoder cost proportional to the interesting steps rather than to
        the answer length.

        Mechanics follow HF beam search: the hypotheses are batched into one
        forward pass, ``past_key_values.reorder_cache`` re-indexes the KV cache
        onto their parents each step (duplicating a row when a hypothesis
        branches, dropping one when it is pruned), pruning keeps the
        ``num_beams`` best-scoring, and the answer returned is the finished
        hypothesis with the best length-normalized score. Unlike HF's, a
        finished hypothesis does not occupy a beam slot: it moves to a separate
        pool and the search runs on at full width until ``num_beams`` of them
        exist.

        The score itself is

            S = sum_t [ log p(y_t) - lambda R_{j(t)} ],

        with ``lambda = cond_beam_risk_weight`` and R_j the Eq. 10
        attribute-conditional Bayes risk of the alternative the step emitted. At
        the default ``lambda = 0`` this is plain cumulative log-probability and
        the search is a likelihood beam. Above it, the branch rule and the
        pruning rule finally speak the same language: without the penalty the
        meaning cutoff decides which alternatives are *offered* to a pruning
        step that ranks them on likelihood alone, so a meaning-central but
        unlikely continuation is reliably proposed and reliably discarded. The
        penalty is what lets it survive -- it makes the search an optimizer of
        the MBR objective over sequences, where ``mbr`` optimizes it greedily
        per token. A step whose entropy gate stayed shut is charged nothing:
        Eq. 10 puts a peaked belief's risk at ~0 anyway.

        Two consequences of a non-zero lambda. The score stops being a
        log-probability, so ``length_penalty`` no longer means what it means in
        HF beam search and cross-strategy comparisons against the ``beam``
        baseline get murkier -- which is why the default leaves it off. And
        R_j enters the objective at every step, so it is computed whether or
        not ``record_risk`` asked for it.

        One departure from a textbook beam is worth being explicit about: the
        score is read off the same temperature-scaled distribution the top-N
        view is built from, so ``temperature`` steers the search here where
        HF's ``beam`` ignores it (at the default 1.0 there is no difference).

        Under ``cond_beam_keep_argmax`` (the default) the branching is additive
        rather than substitutive. The most probable alternative always keeps a
        slot in the branch set, so the greedy continuation stays in the search
        and the meaning rule only ever spends the width left over: an
        alternative it promotes has to out-score the likely token over the rest
        of the sequence to displace it. One consequence to keep in mind when
        configuring such a run -- at ``num_beams=1`` every step's pool shares a
        parent, so pruning to one keeps the highest single-step
        log-probability, and the strategy is exactly greedy whatever the
        meaning cutoff says. The meaning rule needs width to act through.

        Turned off, the branch set is the meaning-central alternatives alone.
        The search then need not contain the greedy path -- a likely token that
        is a meaning outlier gets no beam at all -- so the answer can carry
        less probability mass than greedy's, and ``num_beams=1`` becomes a
        meaningful setting again: a width-1 run follows the meaning consensus
        token by token. ``tests/test_cond_beam.py`` pins both modes.

        How often the gate opened and how often a beam actually widened is left
        in ``self.last_cond_beam_stats`` after the call. It has to live there
        rather than in the return value, which is the four-tuple every strategy
        shares, and it cannot be recovered from the records below: those are
        one hypothesis's path, so they say what the survivor did, not what the
        search did. The counters run over every (hypothesis, step) pair the
        gate was asked about, and carry the measured H(M | C) distribution too,
        so ``cond_beam_vne_threshold`` can be calibrated from a finished run
        rather than guessed before one.

        Returns the same four values as the other strategies. The per-step
        records are those of the *winning* hypothesis -- the pruned branches
        are dropped with their beams -- and their 'risk' field is that step's
        H(M | C), so the generic ``risks`` trajectory downstream stays
        populated with the signal this strategy branched on. When R_j is
        computed at all, each step also carries 'bayes_risk' (R_j of the token
        it emitted, the quantity the score was charged) and 'min_bayes_risk'
        (min_j R_j, the belief-level trajectory the MBR runs store). Each also
        carries 'entropy_gated' and 'gate_open', which separate the two reasons
        a step did not branch -- never measured, or measured and below the
        threshold -- that 'cond_vne' alone cannot tell apart, since a skipped
        step records 0.0.
        """
        encoded = self._encode_chat(prompt)
        eos_ids = set(self.eos_token_ids(stop_at_newline))
        device = self.model.device
        num_beams = max(1, int(num_beams))
        attr = strategy == 'cond_beam_attr'
        branch_mode = ATTR_BRANCH_MODE if attr else cond_beam_branch_mode
        max_branch = num_beams if cond_beam_max_branch is None else cond_beam_max_branch

        with torch.no_grad():
            out = self.model(input_ids=encoded['input_ids'], use_cache=True)
        past = out.past_key_values
        # (B, V): one row per live hypothesis. B is 1 until the first branch.
        logits = out.logits[:, -1, :]

        beams = [{'ids': [], 'score': 0.0, 'steps': []}]
        finished = []

        # Search-wide counters. The records this returns belong to the winning
        # hypothesis alone -- every pruned branch is dropped with its beam --
        # so counting 'expanded' over them describes the surviving path and not
        # the search that produced it. These count every (hypothesis, step)
        # pair the gate was asked about, which is what "how often does a beam
        # expand" actually means.
        stats = {'n_steps': 0, 'n_hypothesis_steps': 0, 'n_entropy_gated': 0,
                 'n_gate_open': 0, 'n_expanded': 0, 'n_successors': 0}
        measured_vne = []

        for t in range(max_new_tokens):
            stats['n_steps'] += 1
            stats['n_hypothesis_steps'] += len(beams)
            views = [self._topn_view(logits[b], top_n, temperature)
                     for b in range(len(beams))]

            # Entropy pre-gate, as in _generate_stepwise: a peaked eta has no
            # dispersion for H(M | C) to find, so it cannot open the branch gate
            # and need not be embedded to prove it.
            gated = []
            for _, _, eta, _ in views:
                entropy = float(torch.special.entr(torch.as_tensor(eta)).sum(dim=-1))
                gated.append(entropy / math.log(max(len(eta), 2))
                             > mbr_entropy_threshold)

            texts = [self._candidate_texts(beam['ids'], view[3])
                     for beam, view in zip(beams, views)]

            # One encoder call for every un-gated hypothesis at once: the beams
            # are independent here, and B separate calls would pay the encoder's
            # fixed cost B times per step.
            embedded = {}
            open_beams = [b for b, is_open in enumerate(gated) if is_open]
            if open_beams:
                flat = [text for b in open_beams
                        for text in encoder_texts(texts[b], question, encoder_prefix)]
                M_all = np.asarray(embed_meaning(flat))
                C_all = np.asarray(embed_attribute(flat))
                offset = 0
                for b in open_beams:
                    n_alt = len(texts[b])
                    embedded[b] = (M_all[offset:offset + n_alt],
                                   C_all[offset:offset + n_alt])
                    offset += n_alt

            # R_j is needed to score with, to record, or neither.
            needs_risk = record_risk or cond_beam_risk_weight != 0.0

            pool = []
            for b, beam in enumerate(beams):
                _, top_probs, eta, cand_ids = views[b]
                risks, min_risk = None, None
                if b in embedded:
                    M, C = embedded[b]
                    masks = self._step_masks(kernel_masks, beam['ids'], cand_ids,
                                             texts[b], len(beam['ids']))
                    res = attribute_conditional_beam_step(
                        M, C, probs=eta, gamma=mbr_gamma,
                        vne_threshold=cond_beam_vne_threshold,
                        distance_threshold=cond_beam_distance_threshold,
                        max_branch=max_branch,
                        keep_argmax=cond_beam_keep_argmax,
                        branch_mode=branch_mode, masks=masks,
                        gamma_attribute=mbr_gamma_attribute,
                        attr_weighted=mbr_attr_weighted,
                        uniform_eta=uniform_eta)
                    if needs_risk and attr:
                        bayes = attribute_aware_bayes_step(
                            M, C, probs=eta, gamma=mbr_gamma, masks=masks,
                            gamma_attribute=mbr_gamma_attribute,
                            weighted=mbr_attr_weighted,
                            uniform_eta=uniform_eta)
                        risks, min_risk = bayes['risks'], bayes['risk']
                    elif needs_risk:
                        bayes = attribute_conditional_bayes_step(M, C, probs=eta,
                                                             gamma=mbr_gamma,
                                                             masks=masks,
                                                             gamma_attribute=mbr_gamma_attribute,
                                                             uniform_eta=uniform_eta)
                        risks, min_risk = bayes['risks'], bayes['risk']
                else:
                    # Gate shut: one successor, the most probable alternative,
                    # and no measured dispersion to report.
                    res = {'branch_idx': [int(np.argmax(eta))], 'expanded': False,
                           'cond_vne': 0.0, 'vne_joint': 0.0, 'vne_attribute': 0.0,
                           'distances': None, 'distance_threshold': None,
                           'branch_mode': branch_mode}
                    if needs_risk:
                        # Eq. 10 puts a peaked belief's risk at ~0 -- the mass
                        # sits on the self-term, which vanishes -- so there is
                        # nothing to charge here and nothing to record. The
                        # attribute-aware risk has no such limit; under
                        # 'cond_beam_attr' this 0 means "not measured".
                        risks = np.zeros(len(cand_ids))
                        min_risk = 0.0

                entropy_gated = b not in embedded
                gate_open = (not entropy_gated
                             and res['cond_vne'] > cond_beam_vne_threshold)
                stats['n_entropy_gated'] += entropy_gated
                stats['n_gate_open'] += gate_open
                stats['n_expanded'] += len(res['branch_idx']) > 1
                stats['n_successors'] += len(res['branch_idx'])
                if not entropy_gated:
                    measured_vne.append(res['cond_vne'])

                logprobs = torch.log(top_probs).tolist()
                for j in res['branch_idx']:
                    # sum log p - lambda sum R_j, accumulated along the
                    # hypothesis. At lambda = 0 this is the plain cumulative
                    # log-probability and the branch is scored exactly as
                    # before; above it, choosing a token the belief disagrees
                    # with about meaning costs the hypothesis score, which is
                    # what lets a meaning-central alternative survive pruning
                    # rather than only be offered to it.
                    penalty = (cond_beam_risk_weight * float(risks[j])
                               if cond_beam_risk_weight != 0.0 else 0.0)
                    step = {'probs': eta,
                            'risk': res['cond_vne'],
                            'cond_vne': res['cond_vne'],
                            'vne_joint': res['vne_joint'],
                            'vne_attribute': res['vne_attribute'],
                            'expanded': res['expanded'],
                            'n_branches': len(res['branch_idx']),
                            # Why the step did or did not branch, which
                            # 'cond_vne' alone cannot say: a step the entropy
                            # pre-gate skipped records 0.0 without ever having
                            # been measured, and reads identically to one that
                            # was measured at 0.0.
                            'entropy_gated': entropy_gated,
                            'gate_open': gate_open,
                            'chosen_idx': j,
                            'chosen_id': cand_ids[j]}
                    if needs_risk:
                        # Two different quantities, so two names: 'bayes_risk'
                        # is R_j of the token this branch emits -- a property of
                        # the token, and what the score is charged -- while
                        # 'min_bayes_risk' is min_j R_j, the belief-level signal
                        # the MBR runs store as their own trajectory, kept so
                        # the two decoders can still be compared step for step.
                        step['bayes_risk'] = float(risks[j])
                        step['min_bayes_risk'] = min_risk
                    if keep_alternatives:
                        # 'meaning_distances' is whichever d_j the active
                        # branch_mode ranked on -- the ungated meaning
                        # distance under 'central', the attribute-gated dispersion
                        # under 'diverse', the attribute-aware risk under
                        # 'attr' -- so 'branch_mode' travels with it
                        # rather than having to be looked up in the run's args.
                        step.update({'candidate_ids': cand_ids,
                                     'candidate_texts': texts[b],
                                     'encoder_texts': encoder_texts(
                                         texts[b], question, encoder_prefix),
                                     'branch_mode': res['branch_mode'],
                                     'meaning_distances': res['distances'],
                                     'distance_threshold': res['distance_threshold'],
                                     'branch_idx': res['branch_idx']})
                    # The parent's step dicts are never mutated after this, so
                    # the branches share them instead of copying the prefix.
                    pool.append({'ids': beam['ids'] + [cand_ids[j]],
                                 'score': beam['score'] + logprobs[j] - penalty,
                                 'steps': beam['steps'] + [step],
                                 'parent': b})

            pool.sort(key=lambda hyp: hyp['score'], reverse=True)
            live = []
            for hyp in pool:
                if hyp['ids'][-1] in eos_ids:
                    finished.append(hyp)
                elif len(live) < num_beams:
                    live.append(hyp)

            if not live or len(finished) >= num_beams or t == max_new_tokens - 1:
                beams = live or beams
                break

            past.reorder_cache(torch.tensor([hyp['parent'] for hyp in live],
                                            device=device))
            next_input = torch.tensor([[hyp['ids'][-1]] for hyp in live],
                                      device=device)
            with torch.no_grad():
                out = self.model(input_ids=next_input, past_key_values=past,
                                 use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            beams = live

        measured = stats['n_hypothesis_steps'] - stats['n_entropy_gated']
        stats.update({
            # Per (hypothesis, step) pair, except gate_open_rate, whose
            # denominator is the pairs that actually reached the encoders --
            # a gate cannot open where it was never evaluated, and dividing by
            # everything would read as "the threshold is too high" when the
            # entropy pre-gate is simply doing its job.
            'mean_beam_width': stats['n_hypothesis_steps'] / max(stats['n_steps'], 1),
            'mean_successors': stats['n_successors'] / max(stats['n_hypothesis_steps'], 1),
            'entropy_gated_rate': stats['n_entropy_gated'] / max(stats['n_hypothesis_steps'], 1),
            'gate_open_rate': stats['n_gate_open'] / max(measured, 1),
            'expansion_rate': stats['n_expanded'] / max(stats['n_hypothesis_steps'], 1),
            # The measured H(M|C) distribution, so the threshold can be
            # calibrated from a run instead of guessed before one.
            'cond_vne_mean': float(np.mean(measured_vne)) if measured_vne else None,
            'cond_vne_max': float(np.max(measured_vne)) if measured_vne else None,
            'cond_vne_quantiles': (
                {q: float(np.quantile(measured_vne, q))
                 for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if measured_vne else None),
            'vne_threshold': cond_beam_vne_threshold,
            # Which construction produced the branch sets these counters
            # describe: 'mean_successors' means something different when the
            # set was ranked by dispersion than when it was cut at a mean.
            'branch_mode': branch_mode})
        # An out-parameter, because the four return values are the contract
        # every strategy shares and widening it here would touch all of them.
        self.last_cond_beam_stats = stats

        best = max(finished or beams,
                   key=lambda hyp: hyp['score'] / max(len(hyp['ids']), 1)
                   ** length_penalty)
        gen_ids = best['ids']
        gen_ids_decoded = self.tokenizer.convert_ids_to_tokens(gen_ids)
        generated_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        return generated_text, best['steps'], gen_ids, gen_ids_decoded

    def _sem_beam_uncertainty(self, prefixes, etas, top_ids, rows,
                              embed_meaning, embed_attribute,
                              entropy_threshold: float,
                              mbr_gamma=DEFAULT_GAMMA, mbr_gamma_attribute=None,
                              kernel_masks: dict = None, question: str = None,
                              encoder_prefix: str = DEFAULT_ENCODER_PREFIX,
                              risk_kind: str = None,
                              mbr_attr_weighted: bool = True,
                              uniform_eta: bool = False,
                              attr_self: bool = DEFAULT_SEM_BEAM_ATTR_SELF):
        """The semantic quantities of each live hypothesis's top-N view at one step.

        H(M | C), the quantity ``cond_beam`` branches on and the post-hoc
        metric reports, measured here for every live hypothesis so that
        ``sem_beam`` can charge it (see :meth:`_generate_sem_beam`). It is high
        where the alternatives agree on the attribute and disagree on what to say
        about it -- a fact slot the belief has not settled -- and ~0 where they
        disagree about the attribute itself or agree on both, which is what
        function-word and punctuation forks look like once the masks are
        applied.

        With ``risk_kind`` the same embeddings also give the per-alternative
        Bayes risk R_i of the step (``mbr_decoding.sem_beam_risks``), which is
        the token-level half of the pruning score. It costs two Gram matrices
        over N = ``top_n`` rows and no extra encoder pass.

        Hypotheses whose top-N entropy is at or below ``entropy_threshold``
        are left out: H(M | C) cannot exceed that normalized entropy, so a
        peaked belief has nothing worth the two encoder passes.

        Parameters
        ----------
        prefixes : list of list of int
            Each live hypothesis's committed token ids.
        etas, top_ids : (B, N) array / list of list of int
            The step's top-N view per hypothesis.
        rows : iterable of int
            The hypotheses to consider; the others are dead beam slots.
        risk_kind : str or None, optional
            One of ``SEM_BEAM_RISK_KINDS`` to measure R_i as well, None
            (default) for H(M | C) alone.
        mbr_attr_weighted : bool, optional
            ``risk_kind='attr'`` only; see ``attribute_aware_risks``.
        attr_self : bool, optional
            ``risk_kind='attr'`` only: keep the candidate in both sums of its
            own risk; see ``sem_beam_risks``.
        uniform_eta : bool, optional
            Weight the alternatives 1/N instead of eta when H(M | C) and R are
            formed (``--uniform_eta``). The entropy gate above still reads the
            real belief: it decides *where* to measure, this decides *how*.

        Returns
        -------
        dict
            Row index -> ``attribute_conditional_vne_step`` result, for the rows
            that were measured, with ``sem_beam_risks``' 'risks', 'raw' and
            'neutral' merged in under ``risk_kind``. A row missing from it was
            entropy-gated.
        """
        wanted = []
        for b in rows:
            eta = np.asarray(etas[b], dtype=float)
            eta = eta[eta > 0]
            entropy = float(-(eta * np.log(eta)).sum() / math.log(max(len(etas[b]), 2)))
            if entropy > entropy_threshold:
                wanted.append(b)
        if not wanted:
            return {}

        texts = {b: self._candidate_texts(prefixes[b], top_ids[b]) for b in wanted}
        # One encoder call for every hypothesis at once: they are independent
        # here, and B separate calls would pay the encoder's fixed cost B times.
        flat = [text for b in wanted
                for text in encoder_texts(texts[b], question, encoder_prefix)]
        M_all = np.asarray(embed_meaning(flat))
        C_all = np.asarray(embed_attribute(flat))

        measured, offset = {}, 0
        for b in wanted:
            n_alt = len(texts[b])
            M, C = M_all[offset:offset + n_alt], C_all[offset:offset + n_alt]
            masks = self._step_masks(kernel_masks, prefixes[b], top_ids[b],
                                     texts[b], len(prefixes[b]))
            measured[b] = attribute_conditional_vne_step(
                M, C, probs=etas[b], gamma=mbr_gamma, masks=masks,
                gamma_attribute=mbr_gamma_attribute, uniform_eta=uniform_eta)
            if risk_kind is not None:
                measured[b].update(sem_beam_risks(
                    M, C, probs=etas[b], gamma=mbr_gamma, masks=masks,
                    gamma_attribute=mbr_gamma_attribute, kind=risk_kind,
                    attr_weighted=mbr_attr_weighted, uniform_eta=uniform_eta,
                    attr_self=attr_self))
            offset += n_alt
        return measured

    def _generate_sem_beam(self, prompt: str, embed_meaning, embed_attribute,
                           top_n: int, temperature: float,
                           max_new_tokens: int, stop_at_newline: bool,
                           keep_alternatives: bool, record_risk: bool,
                           mbr_gamma: float = DEFAULT_GAMMA,
                           mbr_gamma_attribute=None, kernel_masks: dict = None,
                           question: str = None,
                           encoder_prefix: str = DEFAULT_ENCODER_PREFIX,
                           num_beams: int = 4, length_penalty: float = 1.0,
                           sem_beam_uncertainty_weight: float = 0.0,
                           sem_beam_rerank_weight: float = 0.0,
                           sem_beam_entropy_threshold: float = DEFAULT_SEM_BEAM_ENTROPY_THRESHOLD,
                           sem_beam_uncertainty_mode: str = DEFAULT_SEM_BEAM_UNCERTAINTY_MODE,
                           sem_beam_risk_weight: float = 0.0,
                           sem_beam_risk_mode: str = DEFAULT_SEM_BEAM_RISK_MODE,
                           sem_beam_risk_kind: str = DEFAULT_SEM_BEAM_RISK_KIND,
                           sem_beam_attr_self: bool = DEFAULT_SEM_BEAM_ATTR_SELF,
                           sem_beam_action_space: str = DEFAULT_SEM_BEAM_ACTION_SPACE,
                           sem_beam_logp_weight: float = DEFAULT_SEM_BEAM_LOGP_WEIGHT,
                           mbr_attr_weighted: bool = True,
                           uniform_eta: bool = False):
        """Beam search over the full vocabulary as HF runs it, with its steps recorded.

        This is the algorithm the 'beam' baseline gets from ``model.generate``
        (transformers' ``_beam_search`` with ``do_sample=False`` and
        ``early_stopping=True``), re-implemented so that the search is ours to
        steer. With B = ``num_beams``, at every step:

        1. Every live hypothesis is expanded over the whole vocabulary: its
           log-softmax is added to its running score. There is no gate, so a
           hypothesis can branch at any token -- including the function-word
           and punctuation forks where the beam baseline makes most of its
           departures from greedy. (``sem_beam_action_space='topn'`` expands it
           over its own top-N alternatives instead; see below.)
        2. All B x V candidates are ranked together and the top
           K = max(2, 1 + #EOS ids) * B are kept, so that even when the best B
           all end in EOS there are B live ones left to carry on.
        3. A candidate that ends in EOS (or reaches ``max_new_tokens``) is
           finished -- but only if it ranks among the top B of the K. It then
           competes for one of B finished slots on log p / L ** length_penalty,
           L being the generated length including the EOS. The best B
           unfinished candidates become the next beams.
        4. The search stops as soon as all B finished slots are filled (HF's
           ``early_stopping=True``) or no candidate can continue -- at
           ``max_new_tokens`` every surviving beam counts as finished -- and
           returns the best finished hypothesis.

        The details follow HF's code rather than the textbook, so that with
        the same model and settings the answer is the same token for token:
        the prompt is expanded to B identical rows with running scores
        (0, -1e9, ...), so the first step draws from one row only; the scores
        are float32 tensors masked with the same -1e9 offsets; and the
        finished slots keep HF's early-stop heuristic, which under
        ``early_stopping=True`` only bites once every slot is full.
        ``temperature`` does not enter the *likelihood* term: that is a plain
        ``log_softmax`` of the raw logits, as HF's beam reads it. It does shape
        the top-N view eta, and eta is what both semantic terms are built from
        (see below), so at a non-zero lambda or rho it steers the score after
        all -- asymmetrically, since it rescales those two terms and not
        log p. At the default 1.0 there is no difference and the equivalence
        with ``beam`` is exact; away from it, hold it fixed across a
        comparison. ``tests/test_sem_beam.py`` checks the answer against
        ``model.generate``.

        Unlike the 'beam' baseline, the steps come out of the search itself
        rather than a replay: each hypothesis carries its own records and the
        winner's are returned. A record holds the top-N view of the hypothesis
        the step extended ('probs' = eta, as ``_topn_view`` builds it),
        'chosen_id', 'chosen_idx' (its position in that view; None when the
        search took a token outside the top N) and 'logp', the full-vocabulary
        log-probability the score was built from. ``record_risk`` falls back to
        the baseline's replay pass, which rebuilds the steps with the risk.

        Semantic pruning
        ----------------
        The branch set is HF's and stays HF's -- every hypothesis is expanded
        over the whole vocabulary -- so what the semantic quantities steer is
        the score the B x V candidates are *pruned* on. Two terms, both off by
        default; with every weight at 0.0 the search is exactly the one above,
        no encoder is loaded and no arithmetic changes. With
        s_H = -1 under ``sem_beam_uncertainty_mode='evade'`` / +1 under
        ``'seek'`` and s_R = -1 under ``sem_beam_risk_mode='agree'`` / +1 under
        ``'diverse'``:

            S(h o y_t) = S(h) + w_p log p(y_t)
                         + s_H lambda H(M | C)_t(h) + s_R rho R_t(y_t)

        ``sem_beam_uncertainty_weight`` (lambda) prices the *hypothesis*.
        H(M | C)_t(h) is measured over that hypothesis's own top-N view before
        it is extended (:meth:`_sem_beam_uncertainty`), so every child of h
        carries the same amount and the term can only separate h from the
        other live hypotheses. Under 'evade' a continuation that walks into a
        slot whose alternatives share an attribute and disagree about its value is
        charged, and one that says something else -- a different phrasing, a
        fact the model is sure of, or nothing at all -- is not; under 'seek'
        the search walks toward those slots instead, which is the control that
        says how much of 'evade' was the signal rather than a penalty on
        entropy-heavy steps. Since H(M | C) is ~0 at the function-word and
        punctuation forks where a likelihood beam finds most of its gain,
        neither direction disturbs that part of the search. Steps at or below
        ``sem_beam_entropy_threshold`` are charged nothing and skip the
        encoders.

        ``sem_beam_risk_weight`` (rho) prices the *token*: R_t(y_t) is the
        attribute-conditional Bayes risk of the alternative the step emits --
        Eq. 10 under ``sem_beam_risk_kind='cond'``, the attribute-normalized risk
        of 'mbr_attr' under ``'attr'`` (with the candidate kept in both of its
        sums unless ``sem_beam_attr_self`` is False, i.e. Eq. 10 divided by
        the candidate's whole attribute mass), and under ``'joint'`` one minus its
        expected similarity under K_M * K_C (Eq. 10 plus the belief mass that
        does not make its attribute) -- so unlike lambda it does separate one
        child of h from another. Under 'agree' the meaning consensus wins,
        which is the sign ``cond_beam_risk_weight`` uses and the rule ``mbr``
        applies greedily per token, here applied over whole sequences; under
        'diverse' the readings that dispute an attribute the rest of the belief
        shares win. A candidate the top-N view does not contain (the search
        ranks the whole vocabulary) and an 'attr' alternative whose risk is
        +inf (nobody shares its attribute) are both charged the belief's expected
        risk sum_i eta_i R_i, the one value that leaves them neither rewarded
        nor punished relative to their step -- see ``mbr_decoding``'s
        ``sem_beam_risks``. An entropy-gated hypothesis is charged 0, which
        for Eq. 10 is the measurement: a peaked belief's risk really is ~0.

        ``sem_beam_action_space='topn'`` removes the first of those cases
        rather than imputing it: the step ranks only the B x ``top_n``
        candidates the risk is defined over -- the sample-restricted action
        space A of Section 4.2, which every other decoder in this module
        already works under -- so every candidate carries a measured R_i. What
        it gives up is the property that makes this method a controlled
        baseline. The search is then no longer HF's: a token the model ranks
        below N can never be taken however far ahead the hypothesis is, and a
        hypothesis can only finish at a step whose top-N holds an EOS id
        (``max_new_tokens`` still forces one). At N = 20 both are rare --
        ``last_sem_beam_stats['n_out_of_view']`` counts the first on any
        'vocab' run -- but the setting belongs to the run and not to the
        weights: switch it on for every cell of a comparison or none, or the
        lambda cells and the rho cells stop being the same search.

        Both semantic terms are built from the same eta -- the step's top-N
        probabilities renormalized over N -- so neither is independent of the
        model's own belief. Neither double-counts the likelihood term, though:
        eta enters R_j only as the weight on the *other* alternatives i (the
        self-term vanishes, so a token's own probability never scales its own
        risk), and H(M | C) is one number per hypothesis that does not
        reference the emitted token at all. What they do share with log p is a
        limit: a peaked eta drives both to ~0, which is why the entropy
        pre-gate can skip such steps and why neither term disturbs the
        function-word and punctuation forks.

        ``sem_beam_logp_weight`` (w_p, 1.0 by default) weighs the likelihood
        against those two. It is a scale rather than a fifth reading: at w_p =
        1 lambda and rho are priced in nats, and halving it is the same sweep
        as doubling both of them. w_p = 0 is the one qualitative setting -- the
        score is then purely semantic, and the model's own preference among its
        candidates is gone from the ranking. Two configurations cannot work
        there and are refused before the first token: w_p = 0 with rho = 0
        (only the hypothesis-level term is left, and it is the same for every
        child of a hypothesis, so the search would rank tokens by id), and
        w_p = 0 under ``sem_beam_action_space='vocab'`` (V - N candidates tie
        at the imputed R_bar, and are again ordered by id). w_p = 0, rho > 0,
        ``action_space='topn'`` is the coherent one: beam search over the
        sample-restricted action space with Eq. 10 as the whole objective,
        which is what 'mbr' optimizes greedily per token.

        Note that lambda, rho and any w_p != 1 all make the score stop being a
        log-probability, so ``length_penalty`` no longer means what it means in
        HF beam search -- the same caveat ``cond_beam_risk_weight`` carries.

        ``sem_beam_rerank_weight`` re-ranks the finished hypotheses at the end
        by

            S(h) / L ** length_penalty - w * mean_t H(M | C)_t(h),

        the search's own finished score minus the average H(M | C) per token.
        (It is the *re-rank* weight, a third knob, not ``sem_beam_risk_weight``
        above.) It reuses what the search already measured, so it costs
        nothing, and it is the only part that can still change the answer when
        both search weights are 0: there the search is a plain likelihood beam
        and it picks the least committal of the answers that beam found. It is
        additive in H(M | C) exactly as lambda is, so with ``length_penalty=1``
        a search at lambda re-ranked at w orders the finished hypotheses on
        mean log p + s_H (lambda + s_H w) mean H(M | C) -- what differs is that
        lambda also steers which hypotheses survive pruning to be finished at
        all.

        ``self.last_sem_beam_stats`` after the call carries every sequence the
        answer was picked from and not only the one that won: 'slots' are the
        finished hypotheses, 'chosen_slot' indexes them. Each entry holds its
        ids and decoded text, its length, and its score taken apart into the
        three terms that made it -- 'logp_term' (w_p sum log p),
        'uncertainty_term' (s_H lambda sum H) and 'risk_term' (s_R rho sum R),
        each already carrying its weight and sign, so that

            logp_term + uncertainty_term + risk_term = score_sum,
            score_sum / length ** length_penalty     = score,

        and 'rerank_term' / 'rerank_score' on top -- plus the same three
        quantities per step ('step_logp', 'step_cond_vne', 'step_bayes_risk')
        so a total can be checked against where it came from. 'logp' stays the
        raw sum of log p whatever ``w_p`` was. The weights and modes the run
        used are alongside them, so the file says what score produced it.
        """
        encoded = self._encode_chat(prompt)
        eos_list = self.eos_token_ids(stop_at_newline)
        device = self.model.device
        B = max(1, int(num_beams))
        eos_t = torch.tensor(eos_list, dtype=torch.long, device=device)
        K = max(2, 1 + len(eos_list)) * B
        if sem_beam_action_space not in SEM_BEAM_ACTION_SPACES:
            raise ValueError(f'sem_beam action space must be one of '
                             f'{SEM_BEAM_ACTION_SPACES}, got '
                             f'{sem_beam_action_space!r}')
        restrict = sem_beam_action_space == 'topn'
        if restrict:
            # There are only B x top_n candidates to rank now, and HF's K can
            # exceed that when every newline id counts as an EOS. Keeping more
            # than exist would pull the blocked entries below into the top-K.
            K = max(B, min(K, B * top_n))
        top_b = torch.arange(K, device=device) < B
        neg = -1.0e9
        scale = (temperature is not None and temperature > 0
                 and temperature != 1.0)
        lam, rho = sem_beam_uncertainty_weight, sem_beam_risk_weight
        rerank = sem_beam_rerank_weight
        # The directions of the two pruning terms, validated before the first
        # token rather than at the first measured step.
        s_h, s_r = sem_beam_signs(sem_beam_uncertainty_mode, sem_beam_risk_mode)
        if sem_beam_risk_kind not in SEM_BEAM_RISK_KINDS:
            raise ValueError(f'sem_beam risk kind must be one of '
                             f'{SEM_BEAM_RISK_KINDS}, got {sem_beam_risk_kind!r}')
        # Nothing is measured unless a weight asks for it, so the unguided
        # search stays HF's arithmetic exactly (and needs no encoders). R_i is
        # two Gram matrices on top of the embeddings H(M | C) already needs, so
        # it is only computed where rho asks for it.
        risk_kind = sem_beam_risk_kind if rho else None
        measure = bool(lam) or bool(rho) or bool(rerank)
        if measure and (embed_meaning is None or embed_attribute is None):
            raise ValueError('sem_beam with a non-zero uncertainty, risk or '
                             'rerank weight needs both encoders.')
        w_p = sem_beam_logp_weight
        if not w_p:
            # A purely semantic score has to be able to tell one continuation
            # of a hypothesis from another, and every candidate it ranks has to
            # carry a quantity of its own. Neither is true here, and both would
            # fail silently -- the ties break by token id -- so they are
            # refused before anything is generated.
            if not rho:
                raise ValueError(
                    'sem_beam with sem_beam_logp_weight=0 needs a non-zero '
                    'sem_beam_risk_weight: H(M | C) is measured per hypothesis '
                    'and is identical for all of its continuations, so without '
                    'the token-level risk nothing would rank them.')
            if not restrict:
                raise ValueError(
                    "sem_beam with sem_beam_logp_weight=0 needs "
                    "sem_beam_action_space='topn': over the full vocabulary "
                    'every candidate outside the top-N carries the same '
                    'imputed risk, so they would tie exactly and be ordered by '
                    'token id.')

        # HF expands the prompt to B identical rows, of which only row 0 starts
        # live; the -1e9 keeps the other rows' copies of the same candidates
        # out of the first top-K.
        with torch.no_grad():
            out = self.model(input_ids=encoded['input_ids'].repeat(B, 1),
                             use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :]

        running = [{'ids': [], 'steps': [], 'logp': 0.0, 'h_sum': 0.0,
                    'r_sum': 0.0}
                   for _ in range(B)]
        running_scores = torch.full((B,), neg, dtype=torch.float32, device=device)
        running_scores[0] = 0.0
        finished = [None] * B
        finished_scores = torch.full((B,), neg, dtype=torch.float32, device=device)
        finished_done = torch.zeros(B, dtype=torch.bool, device=device)
        # HF's is_early_stop_heuristic_unsatisfied: can a live beam still beat
        # the worst finished one? Once False it stays False.
        can_improve = True
        n_measured = n_live = steps_run = n_out_of_view = 0

        for t in range(max_new_tokens):
            steps_run = t + 1
            logits = logits.to(torch.float32)
            log_probs = torch.log_softmax(logits, dim=-1)
            vocab = log_probs.shape[-1]
            view = torch.softmax(logits / temperature if scale else logits, dim=-1)
            top_probs, top_ids_t = torch.topk(view, top_n, dim=-1)
            etas = (top_probs / top_probs.sum(dim=-1, keepdim=True)).cpu().numpy()
            top_ids = top_ids_t.tolist()

            # The live rows: a dead beam slot carries -1e9 and cannot place a
            # candidate, so it is not worth an encoder pass either.
            live_rows = [b for b in range(B) if float(running_scores[b]) > -1.0e8]
            n_live += len(live_rows)
            measured = (self._sem_beam_uncertainty(
                [hyp['ids'] for hyp in running], etas, top_ids, live_rows,
                embed_meaning, embed_attribute,
                entropy_threshold=sem_beam_entropy_threshold,
                mbr_gamma=mbr_gamma, mbr_gamma_attribute=mbr_gamma_attribute,
                kernel_masks=kernel_masks, question=question,
                encoder_prefix=encoder_prefix, risk_kind=risk_kind,
                mbr_attr_weighted=mbr_attr_weighted,
                uniform_eta=uniform_eta,
                attr_self=sem_beam_attr_self) if measure else {})
            n_measured += len(measured)
            cond_vne = [measured[b]['cond_vne'] if b in measured else 0.0
                        for b in range(B)]
            # R_i per row, and what a candidate the row's top-N view does not
            # contain is charged. An unmeasured row -- dead, or skipped by the
            # entropy pre-gate -- is uniformly 0, so the term cannot reorder it
            # internally; for Eq. 10 that 0 is also the right measurement.
            if risk_kind is not None:
                rows_r = [measured[b].get('risks') if b in measured else None
                          for b in range(B)]
                step_risks = np.stack([np.zeros(top_n) if r is None
                                       else np.asarray(r, dtype=float)
                                       for r in rows_r])
                neutral = [0.0 if rows_r[b] is None
                           else float(measured[b].get('neutral', 0.0))
                           for b in range(B)]
                raw_risks = [None if rows_r[b] is None
                             else np.asarray(measured[b].get('raw', rows_r[b]),
                                             dtype=float)
                             for b in range(B)]

            # 1. Every hypothesis over the whole vocabulary, plus what standing
            # where it stands and taking the token it takes are worth to it.
            # ``running_scores`` already carries w_p * sum of the earlier
            # log p, so weighting this step's is enough.
            accumulated = (log_probs if w_p == 1.0 else w_p * log_probs)
            accumulated = accumulated + running_scores[:, None]
            if lam:
                h_term = torch.tensor(cond_vne, dtype=torch.float32,
                                      device=device)
                accumulated = accumulated + (s_h * lam) * h_term[:, None]
            if rho:
                # (B, V): every entry its row's neutral risk, with the top-N
                # slots overwritten by the measured R_i. B x V float32 is a few
                # MB at the largest vocabularies, and it is the only way to
                # charge a per-token quantity before the B x V ranking below.
                r_term = torch.tensor(neutral, dtype=torch.float32,
                                      device=device)[:, None].repeat(1, vocab)
                r_term.scatter_(1, top_ids_t,
                                torch.tensor(step_risks, dtype=torch.float32,
                                             device=device))
                accumulated = accumulated + (s_r * rho) * r_term
            if restrict:
                # Rank only the sample-restricted action space: each
                # hypothesis's own top-N. -1e12 rather than the -1e9 a dead
                # beam slot carries, so a blocked token in a live row can never
                # outrank a real candidate in a dead one.
                blocked = torch.full_like(accumulated, -1.0e12)
                blocked.scatter_(1, top_ids_t, 0.0)
                accumulated = accumulated + blocked
            accumulated = accumulated.reshape(-1)
            # 2. The top K of all B x V candidates, ranked together.
            topk_scores, topk_idx = torch.topk(accumulated, K)
            parents, tokens = topk_idx // vocab, topk_idx % vocab
            hits = torch.isin(tokens, eos_t) | (t + 1 >= max_new_tokens)
            parents_l, tokens_l = parents.tolist(), tokens.tolist()
            chosen_logp = log_probs[parents, tokens].tolist()

            def extend(k):
                row = parents_l[k]
                parent, token = running[row], tokens_l[k]
                cand = top_ids[row]
                idx = cand.index(token) if token in cand else None
                step = {'probs': etas[row], 'logp': chosen_logp[k],
                        'risk': cond_vne[row] if measure else None,
                        'chosen_idx': idx, 'chosen_id': token}
                if measure:
                    # 'risk' above is the generic trajectory field; these are
                    # the same measurement under the names cond_beam uses, plus
                    # why a step was not measured at all.
                    step.update({'cond_vne': cond_vne[row],
                                 'vne_joint': measured[row]['vne_joint'] if row in measured else 0.0,
                                 'vne_attribute': measured[row]['vne_attribute'] if row in measured else 0.0,
                                 'entropy_gated': row not in measured})
                r_token = 0.0
                if risk_kind is not None:
                    # What the score was charged for this token: its own R_i,
                    # or the belief's expected risk when the search took a
                    # token from outside the top-N view. 'min_bayes_risk' is
                    # min_j R_j over the row, the belief-level trajectory the
                    # MBR runs store -- over the raw risks, so an 'attr' +inf
                    # is excluded rather than replaced.
                    r_token = float(step_risks[row][idx] if idx is not None
                                    else neutral[row])
                    raw = raw_risks[row]
                    finite = None if raw is None else raw[np.isfinite(raw)]
                    step.update({'bayes_risk': r_token,
                                 'bayes_risk_imputed': idx is None,
                                 'min_bayes_risk': (float(finite.min())
                                                    if finite is not None
                                                    and finite.size else None)})
                if keep_alternatives:
                    step.update({'candidate_ids': cand,
                                 'candidate_texts': self._candidate_texts(
                                     parent['ids'], cand)})
                    if risk_kind is not None:
                        step['risks'] = raw_risks[row]
                # The parent's records are never mutated, so the children
                # share them rather than copying the prefix.
                # 'logp' is the raw log-probability of the answer, not the
                # weighted term the score was built from, so a slot's logp is
                # comparable across w_p settings and against the baselines.
                return {'ids': parent['ids'] + [token],
                        'steps': parent['steps'] + [step],
                        'logp': parent['logp'] + chosen_logp[k],
                        'h_sum': parent['h_sum'] + cond_vne[row],
                        'r_sum': parent['r_sum'] + r_token}

            # 3a. The best B unfinished candidates are the next beams.
            live_scores = topk_scores + hits.to(torch.float32) * neg
            next_k = torch.topk(live_scores, B).indices
            # 3b. Finished candidates among the top B compete for the B slots
            # on their length-normalized score.
            normalized = topk_scores / ((t + 1) ** length_penalty)
            if bool(finished_done.all()):
                normalized = normalized + neg
            if not can_improve:
                normalized = normalized + neg
            just_finished = hits & top_b
            normalized = normalized + (~just_finished).to(torch.float32) * neg
            merged_scores = torch.cat((finished_scores, normalized))
            merged_done = torch.cat((finished_done, just_finished))
            keep = torch.topk(merged_scores, B).indices
            finished = [finished[i] if i < B else extend(i - B)
                        for i in keep.tolist()]
            finished_scores, finished_done = merged_scores[keep], merged_done[keep]

            running = [extend(k) for k in next_k.tolist()]
            running_scores = live_scores[next_k]
            # How often the surviving beams took a token their own top-N view
            # did not hold -- i.e. how much work the imputed risk was doing.
            # Always 0 under 'topn', by construction.
            n_out_of_view += sum(step['chosen_idx'] is None
                                 for hyp in running for step in hyp['steps'][-1:])

            # 4. Stop once every finished slot is filled, no live beam can beat
            # the worst of them, or no candidate could continue.
            best_possible = running_scores[0] / ((t + 1) ** length_penalty)
            worst_finished = torch.where(finished_done, finished_scores.min(),
                                         torch.full_like(finished_scores, neg))
            can_improve = can_improve and bool((best_possible > worst_finished).any())
            if not can_improve or bool(finished_done.all()) or bool(hits.all()):
                break

            past.reorder_cache(parents[next_k])
            with torch.no_grad():
                out = self.model(input_ids=tokens[next_k].view(B, 1),
                                 past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]

        def candidate(hyp, slot, score, is_finished):
            """One finished hypothesis, with its score taken apart.

            The three terms are returned with their weight *and* their sign
            already in them, so they add up to 'score_sum' -- the score the
            search accumulated, before the length normalization -- and each one
            can be read on its own against the others. 'logp' stays the raw
            sum of log p whatever ``w_p`` was, so it is still comparable with
            the baselines' likelihood.
            """
            ids, steps = hyp['ids'], hyp['steps']
            length = max(len(ids), 1)
            logp_term = w_p * hyp['logp']
            uncertainty_term = s_h * lam * hyp['h_sum']
            risk_term = s_r * rho * hyp['r_sum']
            score_sum = logp_term + uncertainty_term + risk_term
            # The number the slot was actually kept on, which is score_sum
            # length-normalized -- up to float32 accumulation error.
            score = float(score)
            mean_h = hyp['h_sum'] / length
            return {
                'slot': slot, 'finished': is_finished,
                'ids': list(ids), 'length': len(ids),
                'text': self.tokenizer.decode(ids, skip_special_tokens=False),
                # The score, term by term.
                'logp': hyp['logp'], 'logp_term': logp_term,
                'cond_vne_sum': hyp['h_sum'], 'mean_cond_vne': mean_h,
                'uncertainty_term': uncertainty_term,
                'bayes_risk_sum': hyp['r_sum'],
                'mean_bayes_risk': hyp['r_sum'] / length,
                'risk_term': risk_term,
                'score_sum': score_sum, 'score': score,
                # What the final re-rank does to it, kept apart from 'score' so
                # a run can be re-ranked at another weight after the fact.
                'rerank_term': -rerank * mean_h,
                'rerank_score': score - rerank * mean_h,
                # The same three quantities per step, so a total can be checked
                # against where it came from. None where nothing measured them.
                'step_logp': [s['logp'] for s in steps],
                'step_cond_vne': ([s['cond_vne'] for s in steps]
                                  if measure else None),
                'step_bayes_risk': ([s['bayes_risk'] for s in steps]
                                    if risk_kind is not None else None)}

        # The slots are sorted, so slot 0 is the best finished hypothesis; it
        # only stays empty when no step ran at all.
        # One entry per slot, aligned with ``finished`` so the pick indexes both.
        slots = [None if hyp is None else
                 candidate(hyp, i, float(finished_scores[i]),
                           bool(finished_done[i]))
                 for i, hyp in enumerate(finished)]
        filled = [i for i, slot in enumerate(slots) if slot is not None]
        pick = filled[0] if filled else 0
        if rerank and filled:
            pick = max(filled, key=lambda i: slots[i]['rerank_score'])
        for i in filled:
            slots[i]['chosen'] = i == pick
        self.last_sem_beam_stats = {
            'n_steps': steps_run,
            'n_hypothesis_steps': n_live, 'n_measured': n_measured,
            # Candidates the surviving beams took from outside their own top-N
            # view, out of n_steps x B; 0 by construction under 'topn'.
            'action_space': sem_beam_action_space,
            'n_out_of_view': n_out_of_view,
            # The pruning score this search actually ran, in full: the weights
            # and the direction each term entered with. A file without the mode
            # keys is an 'evade' run (the only direction there was).
            'logp_weight': w_p,
            'uncertainty_weight': lam, 'rerank_weight': rerank,
            'uncertainty_mode': sem_beam_uncertainty_mode,
            'risk_weight': rho,
            'risk_mode': sem_beam_risk_mode,
            'risk_kind': risk_kind,
            # Whether the 'attr' risk kept the candidate in both of its sums.
            # A file without the key is an 'attr' run that left it out.
            'attr_self': (sem_beam_attr_self if risk_kind == 'attr' else None),
            'entropy_threshold': sem_beam_entropy_threshold if measure else None,
            # Whether H(M | C) and R weighted the alternatives 1/N instead of
            # eta (--uniform_eta). The gate above and log p are unaffected.
            'uniform_eta': uniform_eta,
            'length_penalty': length_penalty,
            # Every sequence the answer was picked from, each with its score
            # broken into the terms that made it: logp_term +
            # uncertainty_term + risk_term = score_sum, and score_sum /
            # length ** length_penalty = score. 'chosen_slot' indexes it, the
            # empty slots being dropped.
            'slots': [slots[i] for i in filled],
            'chosen_slot': filled.index(pick) if filled else 0}

        best = finished[pick] if finished[pick] is not None else running[0]
        gen_ids, step_samples = best['ids'], best['steps']
        if record_risk:
            return self._generate_stepwise(
                prompt, strategy='sem_beam', embed_meaning=embed_meaning,
                embed_attribute=embed_attribute, top_n=top_n, temperature=temperature,
                max_new_tokens=max_new_tokens, stop_at_newline=stop_at_newline,
                keep_alternatives=keep_alternatives, record_risk=record_risk,
                mbr_gamma=mbr_gamma, mbr_gamma_attribute=mbr_gamma_attribute,
                forced_ids=gen_ids, kernel_masks=kernel_masks,
                question=question, encoder_prefix=encoder_prefix,
                uniform_eta=uniform_eta)
        return (self.tokenizer.decode(gen_ids, skip_special_tokens=False),
                step_samples, gen_ids,
                self.tokenizer.convert_ids_to_tokens(gen_ids))

    def _generate_hf(self, prompt: str, strategy: str, embed_meaning,
                     embed_attribute, top_n: int, temperature: float,
                     max_new_tokens: int, stop_at_newline: bool,
                     keep_alternatives: bool, record_risk: bool,
                     mbr_gamma: float = DEFAULT_GAMMA, top_p: float = None,
                     num_beams: int = 4, length_penalty: float = 1.0,
                     kernel_masks: dict = None, mbr_gamma_attribute=None,
                     question: str = None,
                     encoder_prefix: str = DEFAULT_ENCODER_PREFIX,
                     uniform_eta: bool = False,
                     dola_layers=DEFAULT_DOLA_LAYERS,
                     dola_repetition_penalty: float = DEFAULT_DOLA_REPETITION_PENALTY,
                     dola_custom_generate: str = DOLA_CUSTOM_GENERATE,
                     contrastive_penalty_alpha: float = DEFAULT_CONTRASTIVE_PENALTY_ALPHA,
                     contrastive_top_k: int = DEFAULT_CONTRASTIVE_TOP_K,
                     contrastive_custom_generate: str = CONTRASTIVE_CUSTOM_GENERATE,
                     contrastive_low_memory: bool = DEFAULT_CONTRASTIVE_LOW_MEMORY):
        """The reference baselines: ``model.generate``, and usually nothing else.

        greedy, sampling, beam search, DoLa and contrastive search are all
        decoding ``generate`` already knows how to run -- the last two through
        their authors' ``custom_generate`` repos, the rest natively -- so the
        library runs them rather than this class re-deriving them token by
        token. These runs exist for the answers
        they produce, so the ids ``generate`` returns are the whole result and
        no per-step records get built.

        ``record_risk``/``keep_alternatives`` do want records, and
        ``generate`` commits to its sequence globally -- there is no
        incremental top-N to observe while it runs. Only then is the answer
        replayed token by token, at a second pass over the sequence,
        recovering the same per-step view the MBR rules store at the
        positions the emitted tokens actually occupy.
        """
        encoded = self._encode_chat(prompt)
        eos_ids = self.eos_token_ids(stop_at_newline)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        gen_kwargs = dict(max_new_tokens=max_new_tokens,
                          eos_token_id=eos_ids,
                          pad_token_id=self.tokenizer.pad_token_id,
                          return_dict_in_generate=True)
        if strategy == 'dola':
            # DoLa is greedy over a contrasted distribution, so the search
            # settings are greedy's -- the reference implementation refuses
            # num_beams > 1 outright -- and what makes it DoLa is the rest:
            #
            #   custom_generate   the authors' code, fetched from the Hub (or a
            #                     local clone of it) and run as published;
            #                     remote code, hence trust_remote_code.
            #   dola_layers       which earlier layers the final one is
            #                     contrasted against; validated in
            #                     resolve_dola_layers, since the Hub code
            #                     asserts on a missing one mid-generation.
            #   output_hidden_states  not optional: transformers only forwards
            #                     it to the forward pass when it is True, and
            #                     the premature-layer logits are read off
            #                     outputs.hidden_states. Without it DoLa
            #                     crashes on a None, which is easy to read as
            #                     "the Hub repo is broken".
            #   repetition_penalty  part of the method (see
            #                     DEFAULT_DOLA_REPETITION_PENALTY), and passed
            #                     explicitly because the library's own default
            #                     is None and the reference code compares it
            #                     against 1.2 numerically.
            gen_kwargs.update(do_sample=False, num_beams=1,
                              custom_generate=dola_custom_generate,
                              trust_remote_code=True,
                              dola_layers=resolve_dola_layers(dola_layers),
                              output_hidden_states=True,
                              repetition_penalty=float(dola_repetition_penalty))
        elif strategy == 'contrastive':
            # Contrastive search is a rule over the model's own top-k, so like
            # dola the search settings are greedy's and the method is in the
            # rest:
            #
            #   penalty_alpha / top_k  the rule itself. `generate` routes on
            #                     these two -- alpha > 0 and k > 1 -- and
            #                     quietly runs GREEDY search when either falls
            #                     outside, hence resolve_contrastive_search.
            #   do_sample=False   with do_sample=True the same top_k is plain
            #                     top-k sampling and penalty_alpha is ignored:
            #                     the routing above sends it to SAMPLE.
            #   use_cache=True    the rule expands each of the k candidates one
            #                     step to read its hidden state, so the
            #                     implementation refuses a run without the KV
            #                     cache. It is the default, and pinned here
            #                     because a model config may say otherwise.
            #   custom_generate   transformers 5 moved contrastive search out
            #                     of the library, and `penalty_alpha` alone now
            #                     raises "requires trust_remote_code=True".
            #                     Naming the repo is what the library's own
            #                     deprecation warning asks for.
            #   cache             the cache the rule's rollback needs, see
            #                     CONTRASTIVE_CACHE_IMPLEMENTATION: it crops a
            #                     token back off the cache and a sliding-window
            #                     layer cannot be cropped, so a gemma run dies
            #                     on the crop with the answer already decoded.
            #                     'dynamic_full' up to transformers 5.14.1, and
            #                     the same cache built by hand after that,
            #                     where the name is gone (contrastive_cache_kwargs).
            #                     A fresh one per call.
            #   low_memory        whether those k expansions run one at a time
            #                     rather than as one batch of k. A cost
            #                     setting only: same tokens either way.
            alpha, k = resolve_contrastive_search(contrastive_penalty_alpha,
                                                  contrastive_top_k)
            gen_kwargs.update(do_sample=False, num_beams=1, use_cache=True,
                              penalty_alpha=alpha, top_k=k,
                              low_memory=bool(contrastive_low_memory),
                              custom_generate=contrastive_custom_generate,
                              trust_remote_code=True,
                              **contrastive_cache_kwargs(self.model.config))
        elif strategy == 'beam':
            gen_kwargs.update(do_sample=False, num_beams=num_beams,
                              length_penalty=length_penalty,
                              early_stopping=True)
        elif strategy == 'greedy' or (temperature is not None and temperature <= 0):
            # Greedy, and 'sampling' at a non-positive temperature: that is a
            # degenerate distribution, which LLM.predict reads as the argmax too.
            gen_kwargs.update(do_sample=False, num_beams=1)
        else:
            # Every sampling knob is pinned here rather than left to the
            # model's own generation_config, which carries a temperature and
            # a top_p/top_k of its own and would otherwise decide what this
            # baseline actually is. top_k=50 is HF's default nucleus cutoff.
            gen_kwargs.update(do_sample=True, num_beams=1, top_k=0,
                              temperature=1.0 if temperature is None else temperature,
                              top_p=1.0 if top_p is None else top_p)

        with torch.no_grad():
            out = self.model.generate(**encoded, **gen_kwargs)

        prompt_length = encoded['input_ids'].shape[1]
        gen_ids = out.sequences[0][prompt_length:].tolist()
        # generate() pads the finished hypothesis out to the batch length;
        # drop everything past the first EOS so the answer ends where it ended.
        if gen_ids and eos_ids:
            n_valid = int(valid_len(torch.tensor([gen_ids]), torch.tensor(eos_ids))[0])
            gen_ids = gen_ids[:n_valid]

        if not (record_risk or keep_alternatives):
            # Nothing asked for the per-step view, so nothing pays for it.
            return (self.tokenizer.decode(gen_ids, skip_special_tokens=False),
                    [], gen_ids, self.tokenizer.convert_ids_to_tokens(gen_ids))

        return self._generate_stepwise(
            prompt, strategy=strategy, embed_meaning=embed_meaning,
            embed_attribute=embed_attribute, top_n=top_n, temperature=temperature,
            max_new_tokens=max_new_tokens, stop_at_newline=stop_at_newline,
            keep_alternatives=keep_alternatives, record_risk=record_risk,
            mbr_gamma=mbr_gamma, mbr_gamma_attribute=mbr_gamma_attribute,
            forced_ids=gen_ids, kernel_masks=kernel_masks,
            question=question, encoder_prefix=encoder_prefix,
            uniform_eta=uniform_eta)

    def generate_with_mbr(self, prompt: str, embed_meaning, embed_attribute,
                          top_n: int = 10, temperature: float = 1.0,
                          max_new_tokens: int = 200, stop_at_newline: bool = False,
                          keep_alternatives: bool = False,
                          mbr_entropy_threshold: float = 0.8,
                          mbr_gamma: float = DEFAULT_GAMMA,
                          mbr_gamma_attribute=None):
        """
        Attribute-conditional Bayes-optimal (sample-restricted MBR) decoding.

        Unlike ``generate_with_topk``, which analyzes a completed
        ``model.generate`` call post-hoc, this method chooses every token
        itself: per step it takes the top-N alternatives, embeds the candidate
        sub-sequences with the meaning and attribute encoders, and emits the one
        minimizing the empirical Bayes risk of Section 4.2 over the restricted
        action space A. That minimum, R_{j*}, is recorded as the task-aware
        uncertainty signal accompanying each emitted token.
 
        Parameters
        ----------
        prompt : str
            Input prompt; formatted with the same chat template as predict().
        embed_meaning, embed_attribute : callable
            ``texts -> (N, d)`` array-like; the meaning and attribute encoders
            applied to the N alternative sub-sequences at each step. Any
            encoder works (sentence-transformers ``.encode``, the fine-tuned
            encoder, ...) as long as it maps a list of strings to a 2-D array.
        top_n : int, optional
            Number of alternatives per step (the N of Section 4.1/4.2).
        temperature : float, optional
            Applied to the logits before the top-N re-normalization eta.
        max_new_tokens : int, optional
            Hard cap on generated tokens. Default 200.
        stop_at_newline : bool, optional
            Treat newline-containing tokens as additional EOS ids, matching
            ``generate_with_topk``. Default False.
        keep_alternatives : bool, optional
            If True, each step additionally stores the candidate ids, texts
            and per-alternative risks -- useful for inspection, heavy for
            long runs.
        mbr_entropy_threshold : float, optional
            Steps at or below this normalized entropy skip the encoders and
            emit the argmax instead. Default 0.8.
        mbr_gamma : float or None, optional
            RBF bandwidth of K_M, and of K_C unless ``mbr_gamma_attribute`` is
            set; None selects the cosine kernel. Default ``DEFAULT_GAMMA``.
        mbr_gamma_attribute : float, 'cos' or None, optional
            K_C's own width ('cos' for the cosine kernel); None (default) ties
            it to ``mbr_gamma``.

        Returns
        -------
        generated_text : str
        step_samples : list of dict
            Per step: 'probs' (eta over the top-N), 'risk', 'chosen_idx',
            'chosen_id', plus 'candidate_ids', 'candidate_texts', 'risks'
            and 'encoder_texts' (what the encoders embedded) when
            ``keep_alternatives``. The steps carry no prefix of their
            own -- step t's committed sequence is ``gen_ids[:t + 1]``.
        gen_ids : list of int
        gen_ids_decoded : list of str

        Notes
        -----
        The returned structure follows ``generate_with_topk`` so the result
        can be fed to the same downstream metrics, with two deliberate
        differences that keep memory and disk bounded: the step's
        distribution is the top-N 'probs' alone, where ``generate_with_topk``
        keeps the top-K logits plus the normaliser that turns them back into
        exact full-vocabulary probabilities, and the per-step
        'current_seq'/'prev_seq' are dropped in favour of slicing
        ``gen_ids``. ``risks = [s['risk'] for s in step_samples]`` is the
        per-token uncertainty trajectory.

        This is ``generate_with_strategy(strategy='mbr')``; the baseline
        strategies it is compared against live there.
        """
        return self.generate_with_strategy(
            prompt, strategy='mbr', embed_meaning=embed_meaning,
            embed_attribute=embed_attribute, top_n=top_n, temperature=temperature,
            max_new_tokens=max_new_tokens, stop_at_newline=stop_at_newline,
            keep_alternatives=keep_alternatives,
            mbr_entropy_threshold=mbr_entropy_threshold,
            mbr_gamma=mbr_gamma, mbr_gamma_attribute=mbr_gamma_attribute)
