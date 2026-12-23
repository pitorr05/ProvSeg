# Evidence-family deletion stability for structured text provenance

This is the implemented methodological proposal, not a verified priority or SOTA
claim. The question is specific: **when local probabilities are high but the
decoded provenance changes after deleting an evidence family, should the system
still return a confident Human/AI label?**

## Computation and information flow

```mermaid
flowchart TD
    X[Final text] --> F[Fixed observer / performer word features]
    X --> C[Context encoder: computed once per window]
    F --> N[Normalization fitted on train]
    N --> H[One shared SeqXNet head]
    C --> H
    H --> M[Full input and each single-family deletion]
    M --> E[Envelope of BMES tag log scores]
    E --> D[One constrained Viterbi path]
    M --> A[Compare individually decoded paths]
    D --> S[Support of the returned class under every declared mask]
    A --> S
    S --> U[Fixed span-min rule and cal-fitted threshold]
    D --> U
    U --> Y[Human / AI / Unknown]
```

The observer/performer statistics share models and can be strongly correlated.
The main example places all six statistics in one family and the context branch
in another. Groups are a partition of the available channels. Family membership
is declared before calibration; it does not imply statistical independence.
With no context and one statistics family, deletion removes every input channel;
that is a deliberately severe prior-only comparison and may destroy coverage.

For G families use M=G+1 masks: full input and each leave-one-family-out input.
Deletion means zeroing normalized evidence or projected context at the head input.
It is a precisely specified intervention, not a reconstruction of missing text.
During training, family dropout uses the same zeroing operation; multiple families
can be dropped together. The loss remains token BMES cross-entropy plus optional
boundary BCE. No extra loss or hidden teacher model is introduced.

## Structured score envelope

Let z[m,t,k] be BMES logits, including the boundary term, under mask m. Define

```text
s[m,t,k] = log_softmax(z[m,t,:])[k]
e[t,k]   = (1-rho) * s[full,t,k] + rho * min_m s[m,t,k]
y*       = constrained_BMES_Viterbi(e)
```

`rho=0` preserves the full-input Viterbi path: log normalization subtracts the same
constant for every tag at a position. `rho=1` gives a lower bound on every path's
additive emission score under every declared mask:

```text
sum_t min_m s[m,t,y[t]] <= min_m sum_t s[m,t,y[t]]
```

Shared transition terms can be added to both sides. Thus the decoder maximizes a
conservative surrogate. This is **not exact sequence-level max-min decoding**.
For intermediate rho the bound applies to the corresponding full/masked score
mixtures, not directly to each masked path score. The envelope is not normalized
and must not be presented as a posterior distribution.

## Confidence tied to actual decoded labels

Sum each mask's softmax tag probabilities over B/M/E/S to obtain local class
probabilities q[m,t,c]. Let c*[t] be the class on y*, and c[m,t] the class on the
individual mask's Viterbi path. The implemented default is

```text
support[t]    = min_m q[m,t,c*[t]]
agreement[t]  = mean_m 1[c[m,t] == c*[t]]
confidence[t] = support[t] * 1[agreement[t] == 1]
run_conf[r]   = min_{t in predicted run r} confidence[t]
answer run r iff run_conf[r] >= lambda; otherwise output Unknown
```

The `soft_consensus` ablation uses `support * agreement`. The
`no_stability_confidence` ablation uses full-input local probabilities. These are
different selection policies and require their own calibration artifacts.

Predictions retain the normalized **full-input** q, as well as `min_support`,
`agreement`, `coalition_confidence`, and `ambiguity`. The existing calibrator accepts
u via q[c*]/(1+u); setting u=q[c*]/max(confidence,1e-12)-1 transmits deletion support
without forging a new probability distribution. At zero support the confidence
is at most 1e-12. Positive thresholds greater than 1e-10 and minimum run pooling
preserve rejection of every disagreeing word. Configuration checks enforce these
conditions for hard consensus.

**Property checked:** every answered word has the same decoded class under all
declared single-family deletion masks. This is a property of fixed-window
interventions with eval dropout disabled. It does not certify new window layouts,
unchanged span boundaries outside answered words, arbitrary input corruption,
unseen models, semantic paraphrases or correct authorship. Stable predictions can
still be consistently wrong. The mask list includes full input, not all 2^G subsets.

Calibration uses the existing fixed-grid Learn-then-Test rule and its IID
document/source assumptions, detailed in [calibration.md](calibration.md).
The new deterministic stability property and the statistical selective-risk
statement are separate. No adversarial or distribution-free OOD theorem is claimed.

## Prior art and the proposed difference

| Related work | What is already known | Specific research question here |
|---|---|---|
| [SeqXGPT, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.73/) | Multi-LM word evidence and structured BMES detection | Does a deletion score envelope plus path-consistent selection help beyond this backbone? |
| [HeMIS](https://arxiv.org/abs/1607.05194) | Learning with incomplete modalities | Treat correlated detector evidence as declared families; evaluate structured word labels rather than missing-modality accuracy alone. |
| [Single-source adversaries, CVPR 2021](https://arxiv.org/abs/2206.12714) | A faulty source can defeat multimodal fusion; inconsistency-aware robustness | Test deletion-induced path changes; do not claim that deletion is equivalent to arbitrary adversarial corruption. |
| [MCCF, 2026 preprint](https://arxiv.org/abs/2608.07183) | Modality dropout, evidential fusion and mask-conditioned conformal coverage | Our proposal operates on a shared BMES head and selective word decisions. Dropout plus conformal calibration alone is not a new contribution. |
| [Azizi, COPA 2026](https://proceedings.mlr.press/v329/azizi26a.html) | Disagreement-aware conformal regression with missing modalities | Our output is an abstaining structured label sequence, not regression intervals. Disagreement-aware uncertainty itself is prior art. |
| [Learn then Test](https://arxiv.org/abs/2110.01052) | Fixed-model risk testing and simultaneous threshold selection | Existing testing machinery is reused, with explicit estimands; no new concentration theorem is claimed. |

The proposed contribution is the **task-specific mechanism and its evaluation**:
family-level interventions, BMES score envelope, decoded-label agreement and
run-level abstention. Combining these ingredients is not by itself proof of
publishable novelty. A complete related-work search must also cover robust
structured prediction, ensemble abstention, sensitivity-based confidence and
multimodal calibration. References above are scoped comparisons, not an exhaustive
absence proof; the 2026 preprint is not labeled A*/Q1.

## Falsifiable experiment plan

1. Compare full-input BMES, rho=0 plus stability, and rho>0 plus stability at matched
   data, context encoder, parameter count and training budget. Report raw F1 and
   answered risk **at matched coverage**, not just lower error after rejecting more.
2. Remove family dropout versus individual-channel dropout; account for correlated
   channels. Singleton families make these two training masks equivalent, so do
   not interpret such a comparison as evidence for grouping.
3. Compare hard/soft/no stability, word selection versus run-min selection, and
   boundary/context/evidence ablations. Report retained words, retained sources,
   calibration failures and short-span recall alongside risk.
4. Measure clean and source/generator/domain/attack shifts separately. Do not
   transfer an IID calibration certificate to a shifted population by assertion.
   Compare with strong sequence/span baselines using consistent label semantics.
5. Use at least three matched training seeds and source-group paired intervals on
   a final independent protocol. The historically exposed tests cannot establish
   a new independent confirmation claim.

Reject the improvement claim if gains disappear at matched coverage, if coverage
collapses, if short AI spans are systematically lost, or if improvements are
explained by extra inference compute. One context forward and G+1 head passes are
required per window; each head reruns its CNN/Transformer. This is more expensive
than one head pass even though the expensive context states are reused.

## Source map

`provseg/models/coalitions.py` contains masks, envelope and confidence;
`models/seqx.py` retains the shared SeqXGPT-derived backbone;
`training/engine.py` connects training masks and prediction diagnostics;
`conformal/selective.py` implements the selection rule;
`workflow.py` binds policies to artifact hashes.
Tests in `test_coalitions.py` check all 8^3 paths for a score-bound example,
rho=0 parity with actual Viterbi, correlated dropout and a confident-but-unstable
counterexample. `test_explicit_workflow.py` executes named CLI train→reload→calibrate→evaluate.

The official SeqXGPT computation, existing channel-Shapley masking and LTT reference
implementations were the code templates. RepreGuard's explicit commands motivated
the public interface. The new coalition module and analysis script are independent
implementations; no MCCF/Azizi architecture or unpublished source is copied.
