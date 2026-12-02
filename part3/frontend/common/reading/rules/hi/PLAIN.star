# PLAIN: words that continue an untagged number, and cues near untagged digits (tags/plain.py).
cue("follows_number", ["hazaar", "hazar", "baje", "bje", "बजे", "बजकर", "तारीख", "rupaye", "rupiya", "रुपये", "रुपए", "लाख",
                       "करोड़", "हज़ार", "हजार"])
cue("untagged_fact_cue", [r"\bhazaar\b", "लाख", "करोड़", "हज़ार", "हजार", "रुपय", "baje", "बजे"])
cue("untagged_time_cue", ["baje", "बजे"])
