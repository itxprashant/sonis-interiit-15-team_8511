# A fresh 1,000-sentence Tamil comparison

The frozen contextual MuRIL editor passed **843/1,000** sentence requirements; the practical frontend passed **673** and the previous guarded character editor **728**. The result combines factual reading and restraint. Read those separately below.

| What a sentence had to do | Sentences | Practical | Guarded character | MuRIL mask | MuRIL mask + agreement |
|---|---:|---:|---:|---:|---:|
| Identifier | 300 | 235 | 279 | 241 | 273 |
| Quantity | 300 | 125 | 122 | 261 | 201 |
| Both roles in one sentence | 100 | 13 | 32 | 80 | 60 |
| All explicit role sentences | 700 | 373 | 433 | 582 | 534 |
| Leave original text alone | 200 | 200 | 195 | 161 | 183 |
| Calendar year | 50 | 50 | 50 | 50 | 50 |
| Exact INR amount | 50 | 50 | 50 | 50 | 50 |
| All 1,000 requirements | 1000 | 673 | 728 | 843 | 817 |

“All explicit” is a subtotal of the first three rows. For dual-role sentences both readings must be verified **in their correct source positions**. For KEEP, exact equality with the original practical text is the requirement; it does not imply the original was a gold pronunciation. For money and years, the factual reading is independently checked in the final text.

The largest gain over the earlier character model is on quantities (122 → 261/300). Both roles in one sentence also improve (32 → 80/100), while standalone identifiers regress (279 → 241/300). The mask editor changed 39 ambiguous replies that should have stayed unchanged; the extra agreement check reduces that to 17. This supports further testing of an explicit keep decision; the practical default was not switched.

## Paired differences

The same 1,000 sentences, the same raw frontend and the original model weights were used for every arm. Wins/losses are individual sentences; intervals resample the 25 domains (5,000 draws), with the carrier frames still shared. They describe sensitivity to this domain mix, not accuracy in Tamil at large.

| Contrast | Scope | Fixed | Regressed | Difference, percentage points | 95% domain interval |
|---|---|---:|---:|---:|---:|
| MuRIL mask editor vs Practical frontend | all | 245 | 75 | +17.0 | +13.6 to +19.9 |
| MuRIL mask editor vs Practical frontend | explicit | 245 | 36 | +29.9 | +25.7 to +33.7 |
| MuRIL mask editor vs Practical frontend | keep | 0 | 39 | -19.5 | -23.5 to -15.5 |
| MuRIL mask editor vs Guarded character editor | all | 199 | 84 | +11.5 | +8.4 to +14.4 |
| MuRIL mask editor vs Guarded character editor | explicit | 197 | 48 | +21.3 | +17.6 to +25.0 |
| MuRIL mask editor vs Guarded character editor | keep | 2 | 36 | -17.0 | -21.5 to -13.0 |
| MuRIL mask + agreement vs MuRIL mask editor | all | 54 | 80 | -2.6 | -5.1 to -0.2 |
| MuRIL mask + agreement vs MuRIL mask editor | explicit | 32 | 80 | -6.9 | -10.1 to -3.6 |
| MuRIL mask + agreement vs MuRIL mask editor | keep | 22 | 0 | +11.0 | +8.0 to +14.0 |

Across the 25 domains (40 sentences each), the mask editor passed more requirements than the guarded character editor in **24**, tied in **0**, and passed fewer in **1**.

## The same written digits in different contexts

The 600 single-role sentences form 300 ID/count pairs with matched digits and carrier frames. Half of the pairs begin with a zero. In this bank the padded strings are five digits, the unpadded strings are four, and each frame uses one padding convention. Treat the zero columns as descriptive, not as an isolated causal effect of adding a zero. The last column requires the same written form to be handled correctly **both times**.

| System | ID starts 0 /150 | ID nonzero /150 | Count starts 0 /150 | Count nonzero /150 | Both /300 |
|---|---:|---:|---:|---:|---:|
| Practical frontend | 149 | 86 | 5 | 120 | 60 |
| Guarded character editor | 150 | 129 | 5 | 117 | 103 |
| MuRIL mask editor | 126 | 115 | 119 | 142 | 205 |
| MuRIL mask + agreement | 148 | 125 | 73 | 128 | 175 |

## Supplement: what the practical money repair changed

The current practical frontend already includes the decimal-precision repair. Separately, all 50 fresh INR sentences were replayed through the earlier renderer on the **same actual GPU-predicted tags**. Replaying the current renderer first had to reproduce all 50 practical outputs byte-for-byte. This historical comparison covers handling of money only; it is not a fifth system score on the 1,000 sentences.

| Monetary cases | N | Earlier correct | Earlier proved wrong value | Earlier error or unverified | Current correct |
|---|---:|---:|---:|---:|---:|
| Three fractional places | 30 | 0 | 30 | 0 | 30 |
| Ordinary decimals | 20 | 20 | 0 | 0 | 20 |
| All amounts | 50 | 20 | 30 | 0 | 50 |

## When the model should leave the original reading alone

An unsupported source decision can be blocked by the complete-span guard or agree with the incumbent, so it need not change the actual output.

| System | Explicit source sites: correct / wrong / abstained (800) | Unsupported choices /200 | Actual KEEP texts changed /200 |
|---|---:|---:|---:|
| Guarded character editor | 216 / 30 / 554 | 46 | 5 |
| MuRIL mask editor | 627 / 74 / 99 | 137 | 39 |
| MuRIL mask + agreement | 480 / 24 / 296 | 103 | 17 |

| KEEP family (50 each) | Guarded character: texts changed | MuRIL mask: texts changed | Mask + agreement: texts changed |
|---|---:|---:|---:|
| neutral | 1 | 26 | 11 |
| negated | 2 | 5 | 3 |
| conflict | 2 | 8 | 3 |
| unbound | 0 | 0 | 0 |

## Language mix and verification coverage

| System | Tamil-only /700 | Tamil-English /300 | Explicit failures with a proved opposite role | Explicit failures with an unverified site |
|---|---:|---:|---:|---:|
| Practical frontend | 489 | 184 | 326 | 1 |
| Guarded character editor | 544 | 184 | 266 | 1 |
| MuRIL mask editor | 605 | 238 | 118 | 0 |
| MuRIL mask + agreement | 607 | 210 | 165 | 1 |

Unverified includes alignment failures and forms outside the verifier's vocabulary. Such rows are **not removed**. A dual-role sentence can occur in both failure columns. Factual proofs accept multiple Tamil and English readings, including equivalent representations of the value. The CSV contains each verifier verdict and its exact portion of the output.

If every explicit-role sentence whose *only* defect is an unverified or unaligned form were actually correct, these are the possible ranges under that assumption (out of 700): Practical frontend 373–374; Guarded character editor 433–434; MuRIL mask editor 582–582; MuRIL mask + agreement 534–535.

## Examples from the compared full texts

**A correction** (first matching row in the frozen shuffled order):

- Written: நாடக அரங்கத்தில் update வந்ததும் பார்த்தேன்; occupied seats என்று காட்டும் மதிப்பு 00596.
- Practical: நாடக அரங்கத்தில் update வந்ததும் பார்த்தேன்; occupied seats என்று காட்டும் மதிப்பு zero zero five nine six.
- MuRIL editor: நாடக அரங்கத்தில் update வந்ததும் பார்த்தேன்; occupied seats என்று காட்டும் மதிப்பு ஐந்நூற்றுத் தொண்ணூற்றாறு.

**An identifier regression** (first matching row in the frozen shuffled order):

- Written: ரயில் நிலையத்தில் reservation reference என்ற field-ல் 2740 என்று தெரிகிறது.
- Practical: ரயில் நிலையத்தில் reservation reference என்ற field ல் two seven four zero என்று தெரிகிறது.
- MuRIL editor: ரயில் நிலையத்தில் reservation reference என்ற field ல் இரண்டாயிரத்து எழுநூற்று நாற்பது என்று தெரிகிறது.

**An unnecessary intervention** (first matching row in the frozen shuffled order):

- Written: நாடக அரங்கத்தில் இந்தப் பெட்டியில் 00348 என்று மட்டும் தெரிகிறது; தலைப்பைக் காணவில்லை.
- Practical: நாடக அரங்கத்தில் இந்தப் பெட்டியில் zero zero three four eight என்று மட்டும் தெரிகிறது; தலைப்பைக் காணவில்லை.
- MuRIL editor: நாடக அரங்கத்தில் இந்தப் பெட்டியில் முந்நூற்று நாற்பத்தெட்டு என்று மட்டும் தெரிகிறது; தலைப்பைக் காணவில்லை.

## What was tested

The dataset is constructed from 25 authored service domains and 28 shared frames; all 1,000 complete wordings remain distinct after replacing their digits. There is no exact raw or digit-masked sentence overlap with 1,411 distinct earlier comparison sources, or local-window overlap with the old role corpus. None of the 100 complete domain cue phrases occurs in the task-training text, but 19 of the 25 Tamil identifier cues end in a familiar word. This is not a vocabulary holdout from MuRIL pretraining. Intervals and conclusions apply to this authored mix. The 700 native-script and 300 code-mixed replies are not recordings; no listener or general natural-corpus holdout was used.

The cluster allocation **190791.cluster** ran the actual MuRIL V2 + CRF tagger, IndicXlit, public MuRIL spelling model and current practical readers on the 1,000 blinded raw texts. Each editor was applied to the resulting complete traced output. The experimental context head received 963 distinct masked windows for 1,050 eligible sites. Local inference with the identical public weights matched all 451 archived cluster posterior and agreement decisions before scoring this set. There were no training updates or new thresholds.

[Frozen protocol](../../../eval/experiments/pronunciation_editor/TAMIL_SENTENCE_1000.md) · [CSV dataset](../../../outputs/retrieval_research/diagnostics/tamil_role_1000_v1/sentences.csv) · [Every output and verdict](../../../outputs/retrieval_research/diagnostics/tamil_role_1000_results_v1/comparison.csv) · [Full report](../../../outputs/retrieval_research/diagnostics/tamil_role_1000_results_v1/report.json) · [Portable ZIP](../../../outputs/retrieval_research/diagnostics/tamil_role_1000_results_v1/tamil_role_1000.zip).
