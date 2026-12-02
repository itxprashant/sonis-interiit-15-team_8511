import re,unicodedata
ZW=dict.fromkeys(map(ord,"‌‍​﻿"))
def eq1(L,s):      # current rule
    s=unicodedata.normalize("NFC",s).translate(ZW)
    if L=="hi":
        s=s.replace("ँ","ं"); s=re.sub("(?<=[ऀ-ॿ])(?<!्)ये(?=ं?$)","ए",s); s=re.sub("(?<=[ऀ-ॿ])(?<!्)यी(?=ं?$)","ई",s)
    return s
G=[("ङ","कखगघ"),("ञ","चछजझ"),("ण","टठडढ"),("न","तथदधस"),("म","पफबभ")]
def eq2(L,s):      # + homorganic nasal = anusvara, medial ये/ए, word-final virama
    s=eq1(L,s)
    if L=="hi":
        s=unicodedata.normalize("NFD",s) if False else s
        for n,cs in G: s=re.sub(n+"्(?=["+cs+"])","ं",s)
        s=re.sub("(?<=[िी])ये","ए",s); s=re.sub("(?<=[िी])यो","ओ",s) ; s=re.sub("्$","",s)
    return s
