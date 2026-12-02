# The languages of the rulebook, in registry order. Each needs a folder with language.star. Their lexicon rows are merged in
# this order (a surface two languages list keeps the first one's value). Add a new language at the end. A folder not
# listed here (bho) is read only for its own pair's replies, with a book that appends it (engine.reading).
languages("en", "hi", "ta", "te")
