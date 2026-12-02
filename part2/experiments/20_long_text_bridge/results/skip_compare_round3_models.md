# Long-text inference: skipped words on the gold sentences (normalised text)

Whisper-large-v3 transcripts; predicted measures, no listening test. Digit set = clips with a code-heavy chunk and spelled digits; digit recall = spelled digits heard / in the text (numerals counted). Long set = every 'longest' sentence x 4 enrollees; CER there (PS normalisation; inflated by numerals, so compare versions, not absolute values).

| version | digit recall (digit set) | all digits heard | CER (digit set) | CER (long set) | n digit / n long |
|---|---|---|---|---|---|
| v2_chunks | 0.915 | 0.830 | 0.576 | 0.613 | 264 / 160 |
| R3_c1_conv_25k | 0.906 | 0.807 | 0.586 | 0.618 | 264 / 160 |
| R3_c1_conv_25k_J | 0.915 | 0.837 | 0.572 | 0.614 | 264 / 160 |
| R3_c1_conv_55k | 0.908 | 0.841 | 0.589 | 0.624 | 264 / 160 |
| R3_c1_conv_55k_b1 | 0.885 | 0.792 | 0.602 | 0.629 | 264 / 160 |
| R3_c2_conv_long_25k | 0.910 | 0.845 | 0.589 | 0.614 | 264 / 160 |
| R3_c2_conv_long_25k_J | 0.922 | 0.848 | 0.566 | 0.599 | 264 / 160 |
| R3_c2_conv_long_50k | 0.911 | 0.837 | 0.576 | 0.608 | 264 / 160 |
| R3_c3_strong_long_25k | 0.910 | 0.830 | 0.575 | 0.618 | 264 / 160 |
| R3_c3_strong_long_25k_J | 0.900 | 0.841 | 0.575 | 0.619 | 264 / 160 |
| R3_c3_strong_long_50k | 0.922 | 0.841 | 0.580 | 0.621 | 264 / 160 |
| R3_c4_orig_long_25k | 0.897 | 0.845 | 0.581 | 0.619 | 264 / 160 |
| R3_c4_orig_long_25k_J | 0.929 | 0.883 | 0.561 | 0.598 | 264 / 160 |
| R3_c4_orig_long_55k | 0.912 | 0.845 | 0.575 | 0.623 | 264 / 160 |
| R3_c4_orig_long_55k_b1 | 0.891 | 0.818 | 0.602 | 0.637 | 264 / 160 |
| R3_c5_conv_long_base_25k | 0.897 | 0.845 | 0.598 | 0.622 | 264 / 160 |
| R3_c5_conv_long_base_25k_J | 0.916 | 0.879 | 0.579 | 0.601 | 264 / 160 |
| R3_c5_conv_long_base_50k | 0.915 | 0.848 | 0.575 | 0.603 | 264 / 160 |
| R3_c6_conv_long_nogop_25k | 0.906 | 0.833 | 0.594 | 0.632 | 264 / 160 |
| R3_c6_conv_long_nogop_25k_J | 0.925 | 0.852 | 0.574 | 0.617 | 264 / 160 |
| R3_c6_conv_long_nogop_55k | 0.926 | 0.845 | 0.589 | 0.624 | 264 / 160 |
| R3_c6_conv_long_nogop_55k_b1 | 0.913 | 0.814 | 0.588 | 0.621 | 264 / 160 |

Paired differences vs v2 (the frozen setting) and v1 (PS bootstrap, 95% CI):

- R3_c1_conv_25k minus v2_chunks, digit_recall (digit set): -0.009 [-0.043, +0.023] (n=264)
- R3_c1_conv_25k minus v2_chunks, cer (long set): +0.005 [-0.015, +0.024] (n=160)
- R3_c1_conv_25k_J minus v2_chunks, digit_recall (digit set): -0.000 [-0.034, +0.031] (n=264)
- R3_c1_conv_25k_J minus v2_chunks, cer (long set): +0.001 [-0.023, +0.023] (n=160)
- R3_c1_conv_55k minus v2_chunks, digit_recall (digit set): -0.007 [-0.037, +0.024] (n=264)
- R3_c1_conv_55k minus v2_chunks, cer (long set): +0.010 [-0.005, +0.028] (n=160)
- R3_c1_conv_55k_b1 minus v2_chunks, digit_recall (digit set): -0.030 [-0.061, -0.001] (n=264)
- R3_c1_conv_55k_b1 minus v2_chunks, cer (long set): +0.016 [-0.004, +0.036] (n=160)
- R3_c2_conv_long_25k minus v2_chunks, digit_recall (digit set): -0.004 [-0.043, +0.031] (n=264)
- R3_c2_conv_long_25k minus v2_chunks, cer (long set): +0.000 [-0.020, +0.021] (n=160)
- R3_c2_conv_long_25k_J minus v2_chunks, digit_recall (digit set): +0.008 [-0.024, +0.039] (n=264)
- R3_c2_conv_long_25k_J minus v2_chunks, cer (long set): -0.015 [-0.038, +0.010] (n=160)
- R3_c2_conv_long_50k minus v2_chunks, digit_recall (digit set): -0.004 [-0.039, +0.029] (n=264)
- R3_c2_conv_long_50k minus v2_chunks, cer (long set): -0.005 [-0.026, +0.017] (n=160)
- R3_c3_strong_long_25k minus v2_chunks, digit_recall (digit set): -0.005 [-0.036, +0.024] (n=264)
- R3_c3_strong_long_25k minus v2_chunks, cer (long set): +0.005 [-0.016, +0.024] (n=160)
- R3_c3_strong_long_25k_J minus v2_chunks, digit_recall (digit set): -0.014 [-0.056, +0.026] (n=264)
- R3_c3_strong_long_25k_J minus v2_chunks, cer (long set): +0.005 [-0.016, +0.028] (n=160)
- R3_c3_strong_long_50k minus v2_chunks, digit_recall (digit set): +0.007 [-0.019, +0.031] (n=264)
- R3_c3_strong_long_50k minus v2_chunks, cer (long set): +0.007 [-0.012, +0.028] (n=160)
- R3_c4_orig_long_25k minus v2_chunks, digit_recall (digit set): -0.017 [-0.047, +0.015] (n=264)
- R3_c4_orig_long_25k minus v2_chunks, cer (long set): +0.005 [-0.013, +0.026] (n=160)
- R3_c4_orig_long_25k_J minus v2_chunks, digit_recall (digit set): +0.014 [-0.020, +0.048] (n=264)
- R3_c4_orig_long_25k_J minus v2_chunks, cer (long set): -0.016 [-0.038, +0.005] (n=160)
- R3_c4_orig_long_55k minus v2_chunks, digit_recall (digit set): -0.003 [-0.033, +0.024] (n=264)
- R3_c4_orig_long_55k minus v2_chunks, cer (long set): +0.010 [-0.010, +0.029] (n=160)
- R3_c4_orig_long_55k_b1 minus v2_chunks, digit_recall (digit set): -0.024 [-0.059, +0.011] (n=264)
- R3_c4_orig_long_55k_b1 minus v2_chunks, cer (long set): +0.023 [+0.001, +0.044] (n=160)
- R3_c5_conv_long_base_25k minus v2_chunks, digit_recall (digit set): -0.018 [-0.055, +0.021] (n=264)
- R3_c5_conv_long_base_25k minus v2_chunks, cer (long set): +0.009 [-0.012, +0.032] (n=160)
- R3_c5_conv_long_base_25k_J minus v2_chunks, digit_recall (digit set): +0.001 [-0.034, +0.039] (n=264)
- R3_c5_conv_long_base_25k_J minus v2_chunks, cer (long set): -0.012 [-0.033, +0.007] (n=160)
- R3_c5_conv_long_base_50k minus v2_chunks, digit_recall (digit set): +0.001 [-0.032, +0.032] (n=264)
- R3_c5_conv_long_base_50k minus v2_chunks, cer (long set): -0.010 [-0.026, +0.007] (n=160)
- R3_c6_conv_long_nogop_25k minus v2_chunks, digit_recall (digit set): -0.009 [-0.035, +0.020] (n=264)
- R3_c6_conv_long_nogop_25k minus v2_chunks, cer (long set): +0.019 [+0.001, +0.038] (n=160)
- R3_c6_conv_long_nogop_25k_J minus v2_chunks, digit_recall (digit set): +0.010 [-0.021, +0.041] (n=264)
- R3_c6_conv_long_nogop_25k_J minus v2_chunks, cer (long set): +0.004 [-0.017, +0.025] (n=160)
- R3_c6_conv_long_nogop_55k minus v2_chunks, digit_recall (digit set): +0.011 [-0.017, +0.041] (n=264)
- R3_c6_conv_long_nogop_55k minus v2_chunks, cer (long set): +0.011 [-0.008, +0.030] (n=160)
- R3_c6_conv_long_nogop_55k_b1 minus v2_chunks, digit_recall (digit set): -0.002 [-0.039, +0.034] (n=264)
- R3_c6_conv_long_nogop_55k_b1 minus v2_chunks, cer (long set): +0.007 [-0.013, +0.028] (n=160)

Digit recall per language and group (digit set):

|                    |   R3_c1_conv_25k |   R3_c1_conv_25k_J |   R3_c1_conv_55k |   R3_c1_conv_55k_b1 |   R3_c2_conv_long_25k |   R3_c2_conv_long_25k_J |   R3_c2_conv_long_50k |   R3_c3_strong_long_25k |   R3_c3_strong_long_25k_J |   R3_c3_strong_long_50k |   R3_c4_orig_long_25k |   R3_c4_orig_long_25k_J |   R3_c4_orig_long_55k |   R3_c4_orig_long_55k_b1 |   R3_c5_conv_long_base_25k |   R3_c5_conv_long_base_25k_J |   R3_c5_conv_long_base_50k |   R3_c6_conv_long_nogop_25k |   R3_c6_conv_long_nogop_25k_J |   R3_c6_conv_long_nogop_55k |   R3_c6_conv_long_nogop_55k_b1 |   v2_chunks |
|:-------------------|-----------------:|-------------------:|-----------------:|--------------------:|----------------------:|------------------------:|----------------------:|------------------------:|--------------------------:|------------------------:|----------------------:|------------------------:|----------------------:|-------------------------:|---------------------------:|-----------------------------:|---------------------------:|----------------------------:|------------------------------:|----------------------------:|-------------------------------:|------------:|
| ('hi', 'longest')  |            0.9   |              0.911 |            0.915 |               0.893 |                 0.902 |                   0.923 |                 0.879 |                   0.908 |                     0.878 |                   0.937 |                 0.888 |                   0.923 |                 0.905 |                    0.873 |                      0.879 |                        0.931 |                      0.916 |                       0.901 |                         0.897 |                       0.924 |                          0.896 |       0.943 |
| ('hi', 'random')   |            0.893 |              0.977 |            0.912 |               0.849 |                 0.968 |                   0.946 |                 0.94  |                   0.897 |                     0.921 |                   0.947 |                 0.872 |                   0.998 |                 0.946 |                    0.886 |                      0.923 |                        0.942 |                      0.942 |                       0.915 |                         0.998 |                       0.96  |                          0.924 |       0.914 |
| ('hi', 'shortest') |            1     |              1     |            1     |               1     |                 1     |                   1     |                 1     |                   1     |                     1     |                   1     |                 1     |                   1     |                 1     |                    1     |                      1     |                        1     |                      1     |                       1     |                         1     |                       1     |                          1     |       0.975 |
| ('ta', 'longest')  |            0.892 |              0.882 |            0.833 |               0.854 |                 0.868 |                   0.874 |                 0.859 |                   0.883 |                     0.887 |                   0.858 |                 0.854 |                   0.88  |                 0.858 |                    0.857 |                      0.865 |                        0.867 |                      0.883 |                       0.847 |                         0.881 |                       0.848 |                          0.926 |       0.833 |
| ('ta', 'random')   |            0.9   |              0.884 |            0.959 |               0.878 |                 0.914 |                   0.931 |                 0.966 |                   0.918 |                     0.92  |                   0.934 |                 0.947 |                   0.918 |                 0.948 |                    0.912 |                      0.918 |                        0.898 |                      0.899 |                       0.945 |                         0.945 |                       0.979 |                          0.869 |       0.942 |
| ('ta', 'shortest') |            0.979 |              0.979 |            0.99  |               1     |                 0.958 |                   1     |                 1     |                   0.99  |                     0.927 |                   0.99  |                 0.979 |                   0.996 |                 0.954 |                    1     |                      0.954 |                        1     |                      0.99  |                       0.99  |                         0.99  |                       1     |                          0.987 |       1     |

CER per language (long set):

| tgt   |   R3_c1_conv_25k |   R3_c1_conv_25k_J |   R3_c1_conv_55k |   R3_c1_conv_55k_b1 |   R3_c2_conv_long_25k |   R3_c2_conv_long_25k_J |   R3_c2_conv_long_50k |   R3_c3_strong_long_25k |   R3_c3_strong_long_25k_J |   R3_c3_strong_long_50k |   R3_c4_orig_long_25k |   R3_c4_orig_long_25k_J |   R3_c4_orig_long_55k |   R3_c4_orig_long_55k_b1 |   R3_c5_conv_long_base_25k |   R3_c5_conv_long_base_25k_J |   R3_c5_conv_long_base_50k |   R3_c6_conv_long_nogop_25k |   R3_c6_conv_long_nogop_25k_J |   R3_c6_conv_long_nogop_55k |   R3_c6_conv_long_nogop_55k_b1 |   v2_chunks |
|:------|-----------------:|-------------------:|-----------------:|--------------------:|----------------------:|------------------------:|----------------------:|------------------------:|--------------------------:|------------------------:|----------------------:|------------------------:|----------------------:|-------------------------:|---------------------------:|-----------------------------:|---------------------------:|----------------------------:|------------------------------:|----------------------------:|-------------------------------:|------------:|
| hi    |            0.611 |              0.615 |            0.62  |               0.63  |                 0.606 |                   0.587 |                 0.605 |                   0.615 |                     0.603 |                   0.619 |                 0.619 |                   0.602 |                 0.614 |                    0.626 |                      0.612 |                        0.589 |                      0.613 |                       0.626 |                         0.626 |                       0.618 |                          0.614 |       0.603 |
| ta    |            0.625 |              0.613 |            0.628 |               0.629 |                 0.622 |                   0.61  |                 0.611 |                   0.621 |                     0.634 |                   0.623 |                 0.618 |                   0.594 |                 0.632 |                    0.648 |                      0.632 |                        0.614 |                      0.594 |                       0.639 |                         0.609 |                       0.63  |                          0.627 |       0.623 |
