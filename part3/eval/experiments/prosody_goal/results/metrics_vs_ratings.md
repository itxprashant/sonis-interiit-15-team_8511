# Card measures against the E5 ratings (Part 2 speaker, one rater per language, 40 clips; 29 Nov 2026)

AUC = P(a clip rated natural scores higher). 0.5 = no relation. For lower-is-better measures (unmarked, rushed, switch_share), below 0.5 is the expected direction. n = 19-21 per language: intervals about +-0.25.

```
n 40 Counter({('ta', 0): 15, ('hi', 0): 10, ('hi', 1): 9, ('ta', 1): 6})
pitch_span    hi  n=19 AUC(natural higher)=0.41
pitch_span    ta  n=21 AUC(natural higher)=0.56
pitch_span    all n=40 AUC(natural higher)=0.46
energy_span   hi  n=19 AUC(natural higher)=0.49
energy_span   ta  n=21 AUC(natural higher)=0.39
energy_span   all n=40 AUC(natural higher)=0.39
rushed        hi  n=19 AUC(natural higher)=0.28
rushed        ta  n=12 AUC(natural higher)=0.63
rushed        all n=31 AUC(natural higher)=0.44
switch_share  hi  n=19 AUC(natural higher)=0.45
switch_share  ta  n=19 AUC(natural higher)=0.7
switch_share  all n=38 AUC(natural higher)=0.55
unmarked      hi  n=19 AUC(natural higher)=0.3
unmarked      ta  n=21 AUC(natural higher)=0.59
unmarked      all n=40 AUC(natural higher)=0.41
rate          hi  n=19 AUC(natural higher)=0.61
rate          ta  n=21 AUC(natural higher)=0.54
rate          all n=40 AUC(natural higher)=0.45
marked_share  hi  n=19 AUC(natural higher)=0.51
marked_share  ta  n=21 AUC(natural higher)=0.46
marked_share  all n=40 AUC(natural higher)=0.47
```
