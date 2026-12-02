# Part 4: fixes for audit items 8, 9 and 10 (no frozen code changed)

## Items 8 and 9: run Part 4 with `safe_run_part4.py` instead of `jobs/run_outputs.sh`

It runs exactly the frozen commands (`scoring.pool_manifests`, then `scoring.make_part4_outputs`), with three guards:

| Guard | Fixes |
|---|---|
| Copies the release to a neutral folder (default `/tmp/p4run`) and rewrites any team manifest that is not UTF-8 (UTF-16, UTF-8 with BOM) as UTF-8. The release itself is not touched | **8**: the frozen pooler silently skips a non-UTF-8 manifest, so that team would get no outputs |
| Checks that every team folder with a CSV (except ours) is in the pooled manifest; stops before scoring if not | **8**: catches any other reason a team is skipped |
| Release copy, pooled manifest and outputs all sit under the neutral folder, so a failed clip is logged as `/tmp/p4run/...`. After the run, it scans every file of `outputs.zip` and `out/part4/` for `/home`, `/scratch`, `/flash`, `/Users`, `/mnt`, `/data`, `/gpfs`, `/lustre` and your username, and stops if one appears | **9**: identifying paths inside `outputs.zip` |

```bash
python3 safe_run_part4.py \
  --repo <path to part4/ of the frozen code> \
  --release <released Part 4 inputs: the folder with one folder per team> \
  --seed <released seed> --code_commit <freeze commit> \
  --work /tmp/p4run          # any neutral path with room for the released audio; must not exist yet
```

- **Environments:** it uses `<repo>/.venv` and `<repo>/pronunciation/.venv` unless you pass `--core_python` / `--pron_python`. The checkpoints must already be cached (`jobs/setup_envs.sh --prefetch`); it runs offline.
- **Result:** `<work>/out/part4/` → copy to `outputs/part4/` of the team outputs, then pack as the README says. `<work>/out/outputs.zip` is Part-4-only and does not go in the team zip.
- **Stops with exit 1** on an unreadable manifest, a missing team, a failed run or an identifying path. **Do not copy or hash anything after a stop.**
- **Tested on 2 Dec** on a mock release with a UTF-16 team manifest, a missing clip, a corrupt clip and our own team mixed in. The UTF-16 team was converted and pooled (33 clips, 2 teams), our team was left out, both broken clips got the documented fallback, and the scan was clean. A clean 30-clip run reproduced the stored reference outputs to within 6e-6.

## Item 10: data_manifest.csv rows without hours

Fix these in the **team's combined `data_manifest.csv`**, a deliverable. Don't edit `part4/data_manifest.csv` inside the frozen code.

| Row | Action |
|---|---|
| `spk_hindi_check` ("SUPERSEDED … stale", hours 0) | delete the row |
| `vaani_bho`, `vaani_tamil` (Part 2 cloning bench) | measure on the cluster: `python3 audio_hours.py <folder of the 100 enrollment clips>` |
| `svarah`, `tamil_acted_tm`, `listener_pack` (Part 2 emotion work) | measure on the cluster the same way; `svarah` and `tamil_acted_tm` also need their licence confirmed (the row says so) |
| `conv_omnivoice` (2,600 clips per language) | the team lead, who holds the audio: `python3 audio_hours.py <hi folder> <ta folder>` |
| `somos` (118-clip pilot) | measure the 118 pilot clips; if the audio is gone, give "118 clips × the corpus's stated average clip length", marked "≈, estimated" |
| `asvspoof21_la` (50 clips scored, audio not kept) | the same: "50 clips × the corpus's stated average clip length", marked "≈, estimated; audio not kept" |
| `e36_tts` (444 Hindi clips) | measure the data folder on whichever machine holds it |
| model rows with an empty `hours_used` (CAM++, ECAPA, UTMOS22, IndicConformer, …) | write `n/a (model, no audio)`: models are not data sources |

`audio_hours.py` sums the duration of every audio file in a folder (or a text file listing paths). It needs only Python; it uses `soundfile` when available.
