# Does the learned Tamil selector have source evidence for its choice?

The fitted subword classifier has intercept −1.231. Under the frozen 0.70
threshold, its intercept alone chooses ID even when none of its learned text
features occurs. On the already-exposed natural validation partition it
proposed ID on 91/104 eligible integers, including 4/7 explicit calendar-year
contexts. The head-supported model intervened in only one of 104. Neither
calendar membership nor coverage is a general spoken-error label.

Freeze a targeted intercept ablation. Keep the original fitted weights and
feature extraction. For the quantity logit L(x), empty-context logit b,
and t = log(0.7 / 0.3), compare: original threshold on L(x); threshold on
L(x) − b alone; and **agreement** of both thresholded decisions, otherwise
abstain. No refit or threshold tuning. This last criterion requires both the
model posterior and input features to support an edit; it cannot introduce
any commitment absent from the original. Compare with the independent
noun-head support rule. These arms are experimental, separate from the
five-arm preregistered GPU study.

Report the exposed authored 576 integer roles and the prior 64 positive / 80
noncommitment stress cases as post hoc. Separately enumerate all candidates
on each raw natural split, including counts of edit types on explicit year
contexts. Do not score unknown natural roles as errors. Add a fresh fixed
negative control in Tamil-English: digits appearing once amid neutral
Latin-only or native Tamil utterances with the intended rule to abstain;
include clear known Tamil head cues as positive controls with new digits and
new clause framing. Include a contrast where the same digits appear in all
roles; separate ID, quantity and no-license results. Author and hash the
control file before scoring. The trained score never sees these targets.
A benefit confined to no-evidence inputs should be reported as such. It
does not establish natural listening quality or novel semantic-head transfer.

The new 96-row control pack (24 unique numeric stems, four matched roles
or no-license surfaces each) has SHA-256
`cf69722b75f0a6bf10e7f00f30e0f62048360304846898d3383afa1213873e61`.

## Whole-number support on ordinary complete replies

The guarded selector's only validation ID choice was the second block of a
whitespace-separated 3+3 digit sequence in a postal address, immediately
before a *different* telephone-number field. The editor has no complete
postal-code reader for the two blocks. Add a separate opt-in boundary rule:
decline either bare group of a 3+3 or 5+5 sequence separated only by
horizontal spaces. The rule does not cross commas, semicolons, newlines or
intervening role words, and may decline an ambiguous pair of quantities.
Compare the original trained+head guard with and without that rule; also
compare the intercept-agreement model with and without it. This is a
post hoc structural intervention, not a learned improvement.

Use the exact 69 natural validation replies that contain *any* prior integer
proposal, covering all 104 sites. Send the same unannotated source texts
through the corrected practical GPU frontend. Report whole outputs changed,
site proposals actually applied, source-alignment rejections, the seven
calendar contexts and the address intervention. Compare all integer policies
against the money-only arm on the same underlying replies. Ineligible replies
cannot contain an integer intervention by construction. No general natural
precision estimate is possible without independent labels or listening.
