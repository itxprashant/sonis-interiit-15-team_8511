# Shared pieces for rule files: load("//lib/shapes.star", "MONTH_WORD", ...). A lib file declares nothing; it only
# defines names for other files to load.

MONTH_WORD = r"[^\d\s,.\-'’]+"           # a written month word (checked against the month table by month_number())
ORD = r"(?:st|nd|rd|th)"                 # English ordinal endings after a day

def date_value(d, mo, y):
    """The value expression of a calendar date from three expressions."""
    return '{"type": "date", "d": %s, "mo": %s, "y": %s}' % (d, mo, y)

def num_value(n, extra = ""):
    """The value expression of a number spec; `extra` adds keys: ', "ord": True'."""
    return '{"type": "num", "n": %s%s}' % (n, extra)
