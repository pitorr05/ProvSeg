# Calibration target and finite-grid testing

The fixed model, preprocessing, decoding, confidence computation and threshold
grid must be independent of the calibration labels. Documents must be IID from
the deployment population; words within a document may be arbitrarily dependent.
The guarantee does not automatically extend to new domains or generators.

When several records share a source document (e.g. original/edited versions),
`group_ids` keeps the entire source as one independent unit. For the document
target, sum answered-record error fractions F_s and answered-record counts A_s
within source s and test `alpha + (F_s - alpha*A_s)/B_records`. A predeclared
`max_group_documents` bounds B_records. For the word target sum errors/answered
words within source and let B bound **all words in the source group**. These
bounded losses control the corresponding ratio of expected group sums; repeated
versions never increase the independent sample count. This can substantially
reduce power, which must be reported rather than treating versions as IID.

Let E_d(t) and K_d(t) be error and answered-word counts for threshold t.

* `risk_target: document`: E[E_d/K_d | K_d > 0]. Use bounded error fractions
  from the answered documents. Conditional on their count, these are IID from
  the conditional answered-document population for each fixed threshold.
* `risk_target: word`: E[E_d] / E[K_d], provided E[K_d] > 0. Fix a support
  bound B before calibration such that every document has at most B words.
  Use Z_d = alpha + (E_d - alpha K_d)/B, retaining zero-answer documents.
  Since 0 <= E_d <= K_d <= B, Z_d is in [0,1]; E[Z_d] <= alpha iff
  E[E_d] <= alpha E[K_d]. This is the target approximated by pooled word risk
  over IID deployment documents. A larger B can make certification conservative.
  Inference rejects documents outside the bound instead of implying a guarantee.

For every fixed grid point use the Hoeffding–Bentkus p-value against mean loss
exceeding alpha, then Bonferroni at delta / grid_size. The union bound gives
simultaneous false-certification probability at most delta, so choosing maximum
coverage among certified thresholds remains valid. Fixed-sequence testing instead
stops at the first non-rejection, including an insufficient-sample test.

No certified threshold means `certified=false` and all abstain; risk is undefined,
not zero. A single finite test sample can exceed alpha even when the population
guarantee holds. Pooled empirical risk and answered-document risk are both
reported and are never relabeled as the other target.

Confidence is the local probability assigned to the **decoded label**, not the
maximum over a different label. The proposed decoder further reduces this by
deletion support and decoded-path agreement, as defined in [method.md](method.md).
The main configuration pools confidence by **minimum** within each predicted run;
mean pooling is a separate option incompatible with hard-consensus claims.
The same rule is fixed and used during calibration and deployment. These local
probabilities are not CRF posterior marginals or causal authorship probabilities.

The CLI's default fixed threshold grid is `[0.5, 0.7, 0.9]`, chosen before fitting,
and can be set with `--calibration_thresholds`. The generic calibrator retains its
legacy denser grid when no grid is supplied. With small calibration samples, even
zero observed error can fail the multiple-testing criterion; report that failure.
Calibration artifacts bind feature-file hashes and the entire confidence policy,
so a different selection rule cannot silently reuse fitted thresholds.

Implementation references: [Learn then Test](https://arxiv.org/abs/2110.01052),
[official bounds.py](https://github.com/aangelopoulos/ltt/blob/main/core/bounds.py),
and the signed selective-loss construction in
[nonmonotonic-crc/selective.py](https://github.com/aangelopoulos/nonmonotonic-crc/blob/main/selective.py).
The latter's stability-based expected-risk guarantee is different from the
high-probability fixed-grid test used here. This implementation is independent;
reference revisions and read-only samples are recorded in the workspace's
`research_notes/source_templates/SOURCES.json`.
