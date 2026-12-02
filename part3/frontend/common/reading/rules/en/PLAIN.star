# PLAIN: words that continue an untagged number, and cues near untagged digits (tags/plain.py).
cue("follows_number", ["lakh", "lakhs", "lac", "crore", "crores", r"cr\.?", "k", "thousand", "rupees?", r"rs\.?", "percent",
                       "am", "pm", r"a\.m\.?", r"p\.m\.?", "hrs", "hours", "o'?clock", "september", "february", "november",
                       "december", "january", "october", "august", "march", "april", "june", "july", "sept", "may", "jan",
                       "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec", "thousand", "lac", "lakhs", "crores"])
cue("untagged_fact_cue", [r"\b(?:lakh|lakhs|lac|crore|crores|cr|k|rupees?|rs|thousand)\b"])
cue("untagged_time_cue", ["hrs"])
