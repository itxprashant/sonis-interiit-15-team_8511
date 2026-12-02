# Long-text inference: skipped words on the gold sentences (normalised text)

Whisper-large-v3 transcripts; predicted measures, no listening test. Digit set = clips with a code-heavy chunk and spelled digits; digit recall = spelled digits heard / in the text (numerals counted). Long set = every 'longest' sentence x 4 enrollees; CER there (PS normalisation; inflated by numerals, so compare versions, not absolute values).

| version | digit recall (digit set) | all digits heard | CER (digit set) | CER (long set) | n digit / n long |
|---|---|---|---|---|---|
| v1_one_call | 0.904 | 0.792 | 0.588 | 0.623 | 264 / 160 |
| v2_chunks | 0.924 | 0.830 | 0.574 | 0.612 | 264 / 160 |
| v3_chunks_codefloor | 0.890 | 0.807 | 0.597 | 0.653 | 264 / 160 |
| v4_chunks_6s | 0.913 | 0.833 | 0.572 | 0.617 | 264 / 160 |
| v4_chunks_4s | 0.911 | 0.841 | 0.580 | 0.612 | 264 / 160 |

Paired differences vs v2 (the frozen setting) and v1 (PS bootstrap, 95% CI):

- v1_one_call minus v2_chunks, digit_recall (digit set): -0.020 [-0.054, +0.014] (n=264)
- v1_one_call minus v2_chunks, cer (long set): +0.011 [-0.014, +0.034] (n=160)
- v2_chunks minus v1_one_call, digit_recall (digit set): +0.020 [-0.013, +0.052] (n=264)
- v2_chunks minus v1_one_call, cer (long set): -0.011 [-0.032, +0.012] (n=160)
- v3_chunks_codefloor minus v2_chunks, digit_recall (digit set): -0.034 [-0.069, -0.003] (n=264)
- v3_chunks_codefloor minus v2_chunks, cer (long set): +0.041 [+0.018, +0.065] (n=160)
- v3_chunks_codefloor minus v1_one_call, digit_recall (digit set): -0.014 [-0.052, +0.021] (n=264)
- v3_chunks_codefloor minus v1_one_call, cer (long set): +0.030 [+0.007, +0.053] (n=160)
- v4_chunks_6s minus v2_chunks, digit_recall (digit set): -0.012 [-0.041, +0.019] (n=264)
- v4_chunks_6s minus v2_chunks, cer (long set): +0.004 [-0.016, +0.025] (n=160)
- v4_chunks_6s minus v1_one_call, digit_recall (digit set): +0.008 [-0.021, +0.037] (n=264)
- v4_chunks_6s minus v1_one_call, cer (long set): -0.006 [-0.029, +0.016] (n=160)
- v4_chunks_4s minus v2_chunks, digit_recall (digit set): -0.014 [-0.047, +0.020] (n=264)
- v4_chunks_4s minus v2_chunks, cer (long set): +0.000 [-0.018, +0.018] (n=160)
- v4_chunks_4s minus v1_one_call, digit_recall (digit set): +0.006 [-0.027, +0.039] (n=264)
- v4_chunks_4s minus v1_one_call, cer (long set): -0.010 [-0.035, +0.014] (n=160)

Digit recall per language and group (digit set):

|                    |   v1_one_call |   v2_chunks |   v3_chunks_codefloor |   v4_chunks_4s |   v4_chunks_6s |
|:-------------------|--------------:|------------:|----------------------:|---------------:|---------------:|
| ('hi', 'longest')  |         0.878 |       0.955 |                 0.905 |          0.892 |          0.884 |
| ('hi', 'random')   |         0.94  |       0.914 |                 0.932 |          0.927 |          0.937 |
| ('hi', 'shortest') |         0.975 |       0.975 |                 1     |          1     |          0.975 |
| ('ta', 'longest')  |         0.848 |       0.856 |                 0.764 |          0.87  |          0.863 |
| ('ta', 'random')   |         0.952 |       0.942 |                 0.958 |          0.937 |          0.968 |
| ('ta', 'shortest') |         1     |       1     |                 1     |          1     |          1     |

CER per language (long set):

| tgt   |   v1_one_call |   v2_chunks |   v3_chunks_codefloor |   v4_chunks_4s |   v4_chunks_6s |
|:------|--------------:|------------:|----------------------:|---------------:|---------------:|
| hi    |         0.629 |       0.601 |                 0.652 |          0.609 |          0.613 |
| ta    |         0.617 |       0.624 |                 0.653 |          0.616 |          0.62  |
