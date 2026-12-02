<!-- Verbatim from the PS (docs/reference/ps.md): Appendix B (section 11) and the facts rule of section 4.6. The LLM judge
     (eval/scoring/llm_judge.py) puts this text in its system prompt; edit it only if the PS changes. -->

## Appendix B: accepted readings policy (Part 3)

This appendix is part of the frozen evaluation rules. List every reading that a fluent bilingual speaker naturally says on a voice-agent call. A reading can use either language of the pair, or mix them the way a speaker does.

| Type | Accepted | Not accepted |
|---|---|---|
| **Amounts** | Indian number words (lakh, crore; Tamil latcham, kodi) in either language. Fractions such as dhai, saade or Tamil irandarai (“two and a half”), where a speaker uses them. Decimal readings such as “two point five crore”. The currency word before or after the number | Reading a symbol literally (“rupee sign”), or a change to a different scale (“twenty-five million”) when the text uses lakh or crore |
| **Dates and times** | Day and month in either language, with the day as an ordinal or a cardinal number. Clock times as a speaker says them, such as `saade chaar baje`, Tamil `naalarai mani` or “four thirty” | Reading the punctuation, as in “four colon thirty” |
| **IDs** (PNR, UPI ID, vehicle number, phone number) | Letters as English letter names. If a part of a UPI ID or email is a word or name, such as rahul or sharma, it can be said as that word. Digits one at a time or in natural groups of two, in either language. Repeated digits can use **“double” or “triple”**, as in “double nine” for 99. “@” as “at” or “at the rate”, and “.” as “dot”. **Every character must be read, in order** | — |
| **Names** | The pronunciation in the reference recording of the name. Spelling variants do not matter, because listeners compare the sound with that recording | — |

## How a fact is marked (PS section 4.6)

**Facts and names (3 pts).** For each amount, date, time and ID, the listener writes down the words that they heard, in any script. The listener does not change the words to digits or symbols. A written answer is correct when it has the same words in the same order as an accepted reading. Script, spelling, spacing and punctuation do not matter. A reading that the contributor did not list is also correct if it follows Appendix B; the organizers mark it as unlisted. For each name, the listener plays the reference recording of the name and answers if the reply said the name the same way. The organizers record each match decision.
