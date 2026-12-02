# CPU control: what do the words immediately around each role say?

Freeze this independent diagnostic before fitting. It is a small stand-alone
source selector, not a Sarvam head or a substitution for its GPU comparison.
Use the same 1,152 narrow or broad training inputs and 576 exposed development
inputs. Score separately on all six Tamil construction families, English and
Hindi; exclude all prior numeric and natural held-out material from fitting.

Mark both complete source lexemes, anonymize both with the same slot symbol,
and replace digit values with one symbol. Tokenize Unicode letter/mark/number
sequences without dropping Indic combining marks. Build one candidate vector
per source mention: language, first/second position, and the three tokens on
either side, encoded by signed distance and language (punctuation is a token).
Use only features seen in the training inputs. The signed difference between
the identifier and quantity mention vectors scores the two roles. Train one
shared, zero-initialized linear scorer using mean binary logistic loss and
L2 penalty 0.01/2, deterministic L-BFGS. A numerical tie within 1e-9 selects
DIGITS. No fitting or threshold selection on evaluation rows.

For narrow and broad training separately compare actual source windows with
training-only mean vectors within language, role type and first/second
position. The control keeps the same feature dimension and fitting code but
removes source-specific neighboring words. Use exactly one eligible legal
source-bound program for each role; re-execute it and report complete fact,
operation and span accuracy, per-role recalls, and paired fixes/regressions.
Hold out constructions rather than other wordings of the same training frame.
These authored cases do not establish natural speech, listening quality or an
improvement over the current Sarvam baseline. No automatic tuning or data creation.
