# proposed_abbreviations.csv: where each row went (30 Nov)

`proposed_abbreviations.csv` (166 rows, Member A, 30 Nov) proposes short forms, titles, units and ambiguous families. This note says
where each row landed in the frontend and where the frontend's reading differs from the CSV's suggestion.

Every new row and sense is behind the tagger guard: it is read only on a word the tagger tagged SHORT or TITLE (a borrowed
SHORT_SENSE also reads it under MEASURE, and under LETTERS when the form has its dot). A word the tagger left plain stays as
written. A plain-word probe over 311 keys (HEAD vs this change) found no new rewrite apart from `incl` (now a plain row) and the
`etc` reading (`etcetera` -> `et cetera`).

## Added

| Where | Rows |
|---|---|
| `frontend/data/short_forms.tsv`, `on = tag`, always | co, corp, bros, sq, dist, cantt, guj (Gujarat), ctrl, wkt (wicket), prod., edn., secy, prez, eg., rs, `cs:Md.` (Mohammad) |
| `short_forms.tsv`, `on = tag`, before a number (`num_next`) | art., vol, fig., u/s, ca., ph. |
| `short_forms.tsv`, `on = tag`, after a number (`num_prev`) | hp |
| `short_forms.tsv`, `on = tag`, next to a number (`num_near`) | jan, feb, mar, apr, jun, jul, aug, sep, sept, oct, nov, dec |
| `short_forms.tsv`, changed | `etc` says `et cetera`; `incl.` became `incl` (`on = plain`; covers both forms) |
| `short_forms.tsv`, changed 1 Dec | `wkt` says `wicket`, not the CSV's `wicket-keeper` (scorecards: 5 wkt, 3 wkt gire; the keeper is `wk`); `conc.` dropped and stays as written (concentrate, concession, concentrated: no one reading) |
| `frontend/data/name_titles.tsv` (mode `title`, `dot_cue = 0`) | ch (Chaudhary), fr (Father), hon, hon'ble (Honourable), maj (Major), mohd (Mohammad), pt (Pandit), rev (Reverend) |
| `rules/en/language.star` `short_sense` + `rules/lib/readers.star` `short_sense_reader` | Sec, MT, wk, Col, Ft., Pt., Rev., Ch., Sch., Cr (cues below) |

## The ambiguous families

| Form | Reading | With no cue |
|---|---|---|
| Sec | section before a number (Sec. 144); sector before a number in an NCR address (Sec 62 Noida); secondary after Sr / Senior / Higher; second after one / ek / a; seconds after a number; capitalised `Sec` secretary; lower-case `sec` second | `SEC` in capitals: letters |
| MT | `MT` after an amount metric tonne(s) (5 lakh MT); `Mt.` before a capitalised word Mount (Mt. Everest) | as written (`100 mt` may be metres) |
| wk | week after one / next / last / every / agle; weeks after a number; wicket-keeper after a name (Pant wk) | as written |
| Col | column before a number (Col 3); Colonel when capitalised | lower-case `col`: as written |
| Ft. | Fort before a name with no number before it (Ft. Kochi); foot after one; else feet | feet |
| Pt. | point before a number; Pandit before a capitalised word (Pt. Nehru) | as written (`pt.` is often patient) |
| Rev. | review before Pet. / Appl. (Rev. Pet.); Reverend before a name | as written |
| Ch. | chapter before a number or a Roman numeral (Ch. IX); Chaudhary before a name | as written |
| Sch. | school after a school word (Sr. Sec. Sch., Govt. Sch.); schedule when capitalised or before a number (Fourth Sch.) | lower-case `sch`: as written |
| Cr | credit next to a ledger word (Cr entry, Dr Cr); crore after an amount (500 Cr) | as written |
| st | lower-case `st` after a number is an ordinal suffix (21 st century): as written | |

The "with no cue" column is where the frontend parts from the CSV. The CSV gives each family a default (pandit, reverend,
colonel, metric tonne, wicket-keeper, crore, section). A default is wrong whenever the other sense is meant and nothing in the
reply says which, so the frontend says the form as written instead. Two families have a safe default: Ft. (feet) and lower-case
`sec` (second, the chat form).

## Already in, or not taken

| CSV rows | Why |
|---|---|
| etc, vs, govt, i.e., No., Pvt., e.g., Dept, ltd, viz, Rd., incl., Sl., approx., bday, ppl, Jn, s/o, Asst, thru, Addl, Distt, Dy., Deptt. | already in `short_forms.tsv` |
| Mr, Prof, Ms (Miz), Smt., Capt, Sh., Mrs (Missus), Gen., Sr, Lt., Jr | already in `name_titles.tsv` or `short_forms.tsv` |
| Dr, St, Dt (dt), min | already `short_sense` families (planner D13 + the short_sense reader) |
| ok / OK / Ok | not taken: tagged SHORT or LETTERS, `OK` is spelled `O K`, which the voice says as okay; plain `ok` stays as written |
| units.tsv: tsp, lb, sqm, hr | already in `measure_units.tsv` (tsp, lb, sqm) and `units.tsv` (hr), which pick singular or plural from the number |
| units.tsv: mn | already in `scale_words.tsv` (million) |
| Rs / Rs. (rupee vs rupees) | MONEY reads the amount and picks the number; the new `rs` row covers only a SHORT-tagged `Rs` with no amount |
| pt. = part | not taken: point and Pandit cover the replies seen; `pt. 2` reads as point two |

## Open

- A HI-tagged dotted form keeps a danda for its dot (`art।`): the span end turns the dot into the Hindi full stop.
- `h/o`, `m/s`, `o/s` on plain words are read as letters.
- `Exp.` (expiry / experience) and `wc` stay in WC-S9.
