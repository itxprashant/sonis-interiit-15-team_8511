# End-term runbook (Part 4)

Commands for producing, checking and packaging the end-term submission. Run everything from the Part 4 folder (`part4/` of
the team repository; the root of the Part 4 development repository).
`PY` is the project interpreter (`.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere).

## Order of the final days (the end-term guidelines' dates, all moved by two days; 23:59 IST)

1. **Freeze, 2 Dec 2026.** Nothing in the code, weights or settings changes after this. Note the frozen commit hash.
2. **3 Dec: inputs.** The organizers release the pooled inputs (a Part 4 manifest and the audio) and a seed.
3. **By 4 Dec: outputs lock.** Run the frozen system on the released manifest with the released seed (section 1), validate (section 2),
   build `outputs.zip` and write its SHA-256 to `outputs_hash.txt` (section 3). Submit `outputs.zip` with `outputs_hash.txt`.
   After this the outputs and the hash do not change.
4. **5 Dec: answers.** When the organizers release the answers, score the locked outputs against them (`scoring/part4_score.py`, see
   `scoring/README.md`) and fill `evaluation.zip`.
5. **By 6 Dec: submission.** Assemble `<team_code>_endterm.zip` with exactly: `report.pdf`, `code.zip`, `outputs.zip`, `evaluation.zip`,
   `data_manifest.csv`, `demo.mp4`, `summary.md`. No other files. The code and the report must not name the institute (use the
   team code); run the identity scan (section 4) on `code.zip` and on the report sources.

Judges re-run the scoring of top teams from the frozen code; a result within 2 % relative of the reported value counts as a match.

## 1. Run Part 4 on the released inputs

First pool the released sets of the other teams into one manifest, leaving our own out (PS: "pooled items never include
your own contributions"; clip ids become `team_id/clip_id`; README section 3.5):

```bash
.venv/bin/python -m scoring.pool_manifests --inputs <released>/part4 --own_team <our team id> \
    --out ../scratch/part4/manifest.csv --report ../scratch/part4/pool_report.json
```

Check in the report that our team was found (or is absent from the release) and that every audio file exists. That
manifest is the `<released manifest.csv>` below.

**Record the frozen commit.** `code.zip` has no `.git`, and in the team repository `part4/` has none of its own, so the
runners cannot always find the commit by themselves. Pass the frozen commit, the commit named at the top of the team
`freeze.txt` (`<frozen_commit>` below), with `--code_commit <frozen_commit>` on `scoring.run_part4`,
`scoring.run_part4_baseline` or `scoring.make_part4_outputs` (which passes it to both runners), or set
`P4_CODE_COMMIT=<frozen_commit>` for `jobs/run_outputs.sh`. Both `run_info.json` files then record it as the code commit,
with a note that it was given. Without it they record the HEAD that git finds for the Part 4 folder (inside the team
repository, that repository's HEAD), or `null` outside any git repository. Check `"code"` in both `run_info.json` files
(system and baseline) before packing. The commit is metadata only; no score depends on it.

On Linux the whole section is `P4_CODE_COMMIT=<frozen_commit> bash jobs/run_outputs.sh <released manifest.csv> <released seed>`
(after `bash jobs/setup_envs.sh --prefetch` once; on a cluster, submit the same command as a batch job with
`P4_CODE_COMMIT` in its environment). It checks every cached checkpoint first (`tools/prefetch_models.py --check`), then runs
`scoring.make_part4_outputs` offline. The steps it runs:

```powershell
$PY -m scoring.run_part4 --input_manifest path\to\released_manifest.csv --output_dir outputs\part4 --seed <released_seed> `
    --code_commit <frozen_commit>
```

Runs naturalness (`e31_raw`, the headline; `--naturalness_model e52` for the supplementary scorer), speaker similarity (`campp_ecapa`) and pronunciation (frozen routing:
Hindi IndicConformer, Tamil P6) one after another, each under `tools/heavy_lock.py` when it exists (`--no_lock` to skip;
`--heavy_lock_script <path>` or `$TTS_HEAVY_LOCK` to use another copy). Use `--pron_python <interpreter>` if pronunciation has its own
environment, and `--aux_cache <npz>` for a precomputed Audiobox/UTMOSv2 cache. A stage that exits non-zero stops the run (exit 1).

Writes to `--output_dir`:

| File | Content |
|---|---|
| `part4_scores.csv` | The submission CSV: `clip_id,criterion,score,predicted_word`; manifest order, criteria in the order naturalness, pronunciation, speaker_similarity; `predicted_word` only on pronunciation rows of clips that have a `target_word`/`contrast` pair (`README.md` section 2.2), empty otherwise |
| `naturalness.csv`, `speaker_similarity.csv`, `pronunciation.csv` | Per-criterion CSVs written by the three CLIs |
| `speaker_similarity_explanations.csv`, `pronunciation_explanations.csv`, `pronunciation_details.csv` | Side files |
| `run_info.json` | Code commit (`--code_commit` when given), versions, model revisions and file hashes, seed, command line, SHA-256 of the manifest and of `part4_scores.csv`, fallback rows. No wall-clock times, so it is reproducible |
| `pronunciation.run_info.json`, `logs/` | Raw stage logs and the pronunciation run info (these hold times and are left out of `outputs.zip` by default) |

Rows the scorers score with their documented neutral fallback (missing, silent or corrupt audio) are kept and listed under
`fallback_rows` in `run_info.json`; the driver prints a warning line for each stage log that mentions one.
The scorers use no random draws; the seed is recorded in `run_info.json` and exported as `PYTHONHASHSEED` and `TTS_SEED`.

**The baselines, and both together.** `outputs.zip` must also hold every baseline's outputs on the same items:

```powershell
# the three baselines (UTMOS22, WavLM-SV, IndicConformer GOP) -> outputs\part4\baseline\part4_baseline_scores.csv
$PY -m scoring.run_part4_baseline --input_manifest path\to\released_manifest.csv --output_dir outputs\part4\baseline --seed <released_seed> `
    --code_commit <frozen_commit>

# or the system and the baselines in one command, then outputs.zip and outputs_hash.txt (Part 4 alone)
$PY -m scoring.make_part4_outputs --input_manifest path\to\released_manifest.csv --seed <released_seed> `
    --output_dir outputs\part4 --zip outputs\outputs.zip --code_commit <frozen_commit>
```

`make_part4_outputs` puts the system in `outputs\part4\system\` and the baselines in `outputs\part4\baseline\`, checks both
CSVs, and zips them under `part4/` (README section 3.5). Without `--zip`, pack the whole `outputs\` folder with section 3
when other parts share the zip; `tools/package_endterm.py` leaves out `logs\` folders at any depth.

## 2. Validate

```powershell
$PY -m scoring.check_part4_output --manifest path\to\released_manifest.csv --scores outputs\part4\part4_scores.csv
```

Checks the exact header, one row per clip and criterion, finite scores, and `predicted_word` values (only `target_word`, `contrast` or
`unclear` on pronunciation rows of minimal-pair clips; empty everywhere else). Prints `RESULT: PASS` or `RESULT: FAIL` and exits 0 or 1.
`run_part4` runs this check itself at the end (`--skip_validate` to turn it off).

## 3. Build code.zip, outputs.zip and the hash

```powershell
$PY tools/package_endterm.py build --commit <frozen_commit> --outputs_dir outputs\part4 --work_dir scratch\pack
```

- `scratch\pack\final\code.zip`: `git archive <frozen_commit>` without `.venv*`, `data/`, `outputs/`, `PART_FOUR_DATASET/` (add
  `--keep_dev_data` to keep it), caches, checkpoints (`.pt .pth .ckpt .safetensors`), keys and files over 25 MB (`--max_file_mb`).
  Excluded paths are listed. Must contain `README.md` and `requirements.txt` at its top level (checked).
- `scratch\pack\final\outputs.zip`: sorted entries, fixed timestamps, so the SHA-256 is reproducible. `logs/` and
  `*.run_info.json` are left out (`--include_volatile` keeps them).
- `scratch\pack\outputs_hash.txt`: SHA-256 of `outputs.zip`. It is submitted next to the ZIP and is not part of the final ZIP.

Copy `report.pdf`, `evaluation.zip`, `data_manifest.csv`, `demo.mp4` and `summary.md` into `scratch\pack\final` (the tool does not create
them), then:

```powershell
$PY tools/package_endterm.py check --final_dir scratch\pack\final
```

It lists missing files, refuses extra files, checks `code.zip` content, that `evaluation.zip` is a non-empty zip, and that `outputs.zip` still
matches `outputs_hash.txt`. Adding `--final_zip <team_code>_endterm.zip` to `build` (after the five files are in place) also writes the final ZIP
once all checks pass; running `build` again rebuilds `code.zip` and `outputs.zip` and leaves the five copied files alone.

## 4. Identity and credential scan

```powershell
$PY tools/scan_for_identity.py scratch\pack\final\code.zip
$PY tools/scan_for_identity.py . --git_tracked
$PY tools/scan_for_identity.py path\to\report_sources --patterns my_patterns.txt
```

Scans text files, file names and zip entry names (nested zips included). A few generic credential patterns (private keys,
Hugging Face tokens, Windows user folders) are built in. The team's identity patterns are **never committed**, so that
`code.zip` cannot carry them: keep them in `tools/identity_denylist.local.txt` (git-ignored; one case-insensitive regular
expression per line, written as fragments so the file does not match itself), or pass `--patterns <file>` or set
`$TTS_IDENTITY_PATTERNS`. Without a team file the scan warns and checks the built-in patterns only. Hits are printed as
`file:line` with the matched text redacted; binary files are listed as skipped (PDF and image metadata are not inspected:
check `report.pdf` properties by hand). Exit 0 = PASS, 1 = FAIL.

## 5. Dry run on development data

`scoring/dev_manifest.csv` is a 12-clip subset of `PART_FOUR_DATASET` (relative paths only). `PART_FOUR_DATASET/` is our team's mid-term Part 4 test set (the `part4/` folder of the mid-term `test_set.zip`; its
`inputs/manifest.csv` has SHA-256 `a47409156cd825e546706ec99d2876bb33cb382e910d0e8e48ecdadc235a9bcf`). It is not in code.zip: unpack that set as `PART_FOUR_DATASET/` to
re-run this.

```powershell
$PY -m scoring.run_part4 --input_manifest scoring\dev_manifest.csv --output_dir scratch\dry --seed 0
```

Tests (no models): `$PY -m pytest scoring/tests pronunciation/tests naturalness/tests baselines/tests -q`.

## Exact UTMOSv2 for E52 (optional)

`naturalness.score --model e52` uses UTMOSv2 only if the `utmosv2` package is importable in its own environment;
otherwise it substitutes UTMOS22 and warns on stderr. To use the exact values, install UTMOSv2 in a separate
environment (it upgrades `torch`, so do not put it in the scorer's or the Audiobox environment), then:

    <utmosv2 python> tools/make_utmosv2_cache.py --input_manifest inputs/manifest.csv --output outputs/aux_cache.npz
    python -m naturalness.score --model e52 --input_manifest inputs/manifest.csv --output_scores outputs/naturalness.csv --aux_cache outputs/aux_cache.npz

Cost: about 5.2 s per clip per fold on 4 CPU threads (5.8 s clip), five folds, so about 26 s per clip. On 3 dev clips the
E52 scores differed from the UTMOS22 fallback by at most 0.005 (3.9338 vs 3.9376, 3.8757 vs 3.8709, 4.0811 vs 4.0811).
