# Hindi helper tables, read by rules/hi/functions.py through engine().table("hi", name).
# feminine forms of the ordinals that do not end in वां (the rest swap वां for वीं)
table("ordinal_fem", {"पहला": "पहली", "दूसरा": "दूसरी", "तीसरा": "तीसरी", "चौथा": "चौथी", "छठा": "छठी"})
# the word for a part of the day written next to a clock time
table("part_word", {"morning": "सुबह", "noon": "दोपहर", "afternoon": "दोपहर", "evening": "शाम", "night": "रात"})
