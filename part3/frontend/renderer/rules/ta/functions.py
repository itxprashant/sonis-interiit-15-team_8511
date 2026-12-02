"""Python helpers the Tamil readers call by name (declared in language.star with functions(...) and hook(...))."""
from __future__ import annotations

from frontend.common.reading import tables
from frontend.common.reading.verbalisers import tamil as TA
from frontend.renderer.engine import engine


def hour_word(h):
    """The hour as said before மணி: ஒரு மணி, not ஒன்று மணி; past 12 (a duration: 14:30 hrs) the cardinal."""
    return TA.HOUR[h] if 0 <= h < len(TA.HOUR) else TA.cardinal(h)


def half_hour_word(h):
    """Half past: நான்கரை."""
    return TA.HALF_HOUR[h]


def daypart_ta(hh):
    return TA.daypart(hh).strip()


def part_ta(part, h=None, ap=None) -> str:
    """The part of the day said before a clock time: the written one (இரவு 2 மணி stays இரவு, 12 noon is மதியம்), else
    the one the hour gives (am / pm or a 24-hour clock); '' when neither is known."""
    if part:
        return engine().table("ta", "part_word").get(part, "")
    if h is None or not (ap or h > 12 or h == 0):                # 00:45 is a 24-hour clock too: இரவு
        return ""
    return daypart_ta(h if h > 12 else h % 12 + (12 if ap == "pm" else 0))


def foreign_words(cur):
    """(major, minor) of a foreign currency in Tamil; '' where the table has none (the reader then says it in English)."""
    main, sub, _ = tables.currency_extra().get(cur, ("", "", 2))
    return main, sub


def with_ending(reading, written, stem):
    """A written case ending stays on the reading: the clock word written மணிக்கு makes '... மணி' '... மணிக்கு'; after
    நிமிடம் the ending is glued on and the sandhi (tidy) makes நிமிடத்துக்கு."""
    if not written or not written.startswith(stem) or written == stem:
        return reading
    ending = written[len(stem):]
    head, _, last = reading.rpartition(" ")
    if last.startswith(stem):                                   # லட்சம் written லட்சத்துக்கு: the written word
        return (head + " " if head else "") + written
    if reading.endswith(stem):
        return reading + ending
    return reading + ending


def with_dative(reading):
    """The reading with the dative ending glued on and the sandhi made: ஐந்நூறு ரூபாய்க்கு, இரண்டு மணி நேரத்துக்கு."""
    head, _, last = reading.rpartition(" ")
    last += "க்கு"
    for rx, rep in TA.SANDHI:                                   # the whole reading is the renderer's: no stem guard
        last = rx.sub(rep, last)
    return (head + " " if head else "") + last


def tidy(s):
    return TA.apply_sandhi(s)
