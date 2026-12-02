# Part 3 mid-term test set

- `inputs/<pair>.jsonl`: one reply per line, `{id, text}`. hi-en is Latin-script Hinglish; ta-en is Tamil script with English in Latin.
- `answers/<pair>.jsonl`: per reply, `facts` (every amount, date, time and ID: `span`, its `start`/`end` character offsets in `text`, and
  the accepted `readings` under Appendix B, in either language) and `names` (`span`, offsets, and the `recording` of the accepted pronunciation).
- `answers/names/`: the name recordings (WAV), consent on the Appendix D template kept by the team.
- Reading policy: script, spelling, spacing and punctuation never matter; a reading not listed is still correct if it follows Appendix B.
