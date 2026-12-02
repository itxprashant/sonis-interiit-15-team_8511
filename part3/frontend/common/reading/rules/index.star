# The languages of the rulebook, in registry order. Each needs a folder with language.star.
# Order matters in one place: written cues of the same key are joined into the shared parse patterns in this order, and a
# regex tries its alternatives left to right. Add a new language at the end.
languages("en", "hi", "ta", "te")
