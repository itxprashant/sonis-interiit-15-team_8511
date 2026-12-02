"""Write the Part 2 record of freeze.txt (pasted verbatim into the team freeze.txt): SHA-256 of every trained weight and
donor-bank file, of every public checkpoint file the frozen system and the scored baseline (zero-shot OmniVoice) load,
the Seed-VC code commit, the model revisions of include/config.py, and the generation commands and seeds.

    python -m tools.freeze_hashes [--out freeze_part2.txt] [--df-dir DIR] [--silero-dir DIR] [--weights-note TEXT]
    python -m tools.freeze_hashes --refresh        # no large files or models needed (see below)

Paths in the output are relative (models/<name>/..., large/...), never absolute. Next to --out it also writes
<out stem>_files.tsv: one row per hashed file (group, path, bytes, sha256). A group's digest is the SHA-256 of its
sorted "path<TAB>sha256" lines. Hashing reads several GB: run it as a batch job, in the environment the system runs in
(so that the installed silero_vad package is the one hashed).
  --df-dir        DeepFilterNet3 folder (default: P2_DF_MODEL_DIR, else ~/.cache/DeepFilterNet/DeepFilterNet3)
  --silero-dir    the installed silero_vad package folder (default: P2_SILERO_PKG, else the importable package)
  --weights-note  what large/weights holds, for the header (default: SHIPPED below; change both with the weights)
  --refresh       keep the checkpoint sections (weights, bank, public checkpoints) of the existing --out and the non-code
                  rows of its _files.tsv; recompute the header, the code digest and the commands (after an edit of the
                  Part 2 code or of the commands, without the cluster)
Every large/ file hashed (or kept) must equal its row in large_files.tsv. Exit status 1 when anything is NOT FOUND,
MISMATCH or differs from large_files.tsv (the file is still written, so the problem can be read in it).
"""
import argparse
import csv
import fnmatch
import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from include import config as C  # noqa: E402

# public checkpoints: folder under P2_MODELS_DIR -> who loads it
PUBLIC = {
    'omnivoice': 'final step 5 base + zero_shot baseline (incl. audio_tokenizer/)',
    'indic-transcribe-flex': 'final step 4 + zero_shot baseline: automatic enrollment transcript (hi, ta)',
    'whisper-large-v3': 'final steps 4 and 6 (word timestamps, en enrollment transcript) + zero_shot baseline '
                        '(en enrollment transcript); PS CER tool',
    'spkrec-ecapa-voxceleb': 'final step 2 (donor retrieval)',
    'seed-vc': 'final step 3 base checkpoint (se_db.pt: Seed-VC training only)',
    'whisper-small': 'final step 3 content encoder',
    'campplus': 'final step 3 style encoder',
    'bigvgan-v2-22khz-80band-256x': 'final step 3 vocoder',
    'wavlm-base-plus-sv': 'PS speaker-similarity tool (scoring)',
}
BANK_TABLES = ('bank.parquet', 'emb_ecapa.npy', 'means.json', 'clips_manifest.csv')
BANKS = (('bank', 'final system'), ('bank_voice_gain_baseline', 'voice-gain baseline'))   # large/<folder>, system
SHIPPED = ('final: OmniVoice LoRA a_gop checkpoint 30000, Seed-VC b_ws_cbt ema-8000; '      # what large/weights holds
           'voice-gain baseline: OmniVoice LoRA a_vg checkpoint 30000, Seed-VC b_ws_vg ema-8000; a GOP recogniser per system')
OUR_TEAM = '8511'                     # --own-team of the commands: our team id, as the released folders spell it
TOP_SKIP = {'work', 'models', 'large', 'data', 'third_party', 'envs'}   # part2/.gitignore (root)
ANY_SKIP = {'__pycache__', '.git', '.pytest_cache', '.ipynb_checkpoints', '.venv'}
SKIP_EXT = {'.pyc', '.wav', '.flac', '.mp3', '.ogg', '.opus', '.m4a'}
OWN = ('freeze_part2.txt', 'freeze_part2_files.tsv')
EXPERIMENT_SKIP = {'weights'}   # experiments/<folder>/weights/: research weights from S3 (root large_files.tsv; git-ignored)
HASHED = 'trained weights (large/weights'           # first line of the sections that need the large files and models
COMMANDS = 'generation commands and seeds'          # first line of the commands section
MARKS = ('NOT FOUND', 'MISMATCH', 'local changes')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def digest(rows):
    return hashlib.sha256(''.join(f'{p}\t{h}\n' for p, _, h in sorted(rows)).encode()).hexdigest()


def hash_files(pairs, workers=4):
    """[(shown path, real path)] -> [(shown path, bytes, sha256)]"""
    with ThreadPoolExecutor(workers) as ex:
        hs = list(ex.map(lambda pr: sha256(pr[1]), pairs))
    return [(s, Path(r).stat().st_size, h) for (s, r), h in zip(pairs, hs)]


def is_doc(path):
    """A repository's own metadata or document (C.REPO_DOC_FILES): not hashed, no code reads it."""
    return any(fnmatch.fnmatch(Path(path).name, g) for g in C.REPO_DOC_FILES)


def model_files(name):
    d = C.MODEL[name]
    listed = C.HF[name][2]
    if listed:
        return [(f'models/{name}/{f}', d / f) for f in listed if (d / f).is_file() and not is_doc(f)]
    return [(f'models/{name}/{p.relative_to(d).as_posix()}', p) for p in sorted(d.rglob('*'))
            if p.is_file() and '.cache' not in p.relative_to(d).parts and not is_doc(p)]


def recorded_revision(name):
    """The commit the Hugging Face download recorded on disk (first line of a .metadata file), if any."""
    for m in sorted((C.MODEL[name] / '.cache' / 'huggingface' / 'download').glob('*.metadata')):
        return m.read_text().split('\n', 1)[0].strip()
    return ''


def git_commit(d):
    """HEAD of a checkout and whether it has local changes (safe.directory: the checkout may belong to another user)."""
    try:
        head = subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(d), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(d), 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True).stdout.strip()
        return head, bool(dirty)
    except Exception:                                    # noqa: BLE001
        return 'NOT FOUND', False


def code_files(root):
    """The Part 2 source folder as git tracks it: part2/.gitignore's root folders, caches and audio left out (the skips
    hold only at the top for work/, models/, data/, ...: src/training/data/ is code), experiments/<folder>/weights/
    (git-ignored research weights), and this record."""
    out = []
    for p in sorted(root.rglob('*')):
        rel = p.relative_to(root)
        if (p.is_file() and rel.parts[0] not in TOP_SKIP and not set(rel.parts[:-1]) & ANY_SKIP
                and not (rel.parts[0] == 'experiments' and set(rel.parts[2:-1]) & EXPERIMENT_SKIP)
                and p.suffix not in SKIP_EXT and rel.as_posix() not in OWN):
            out.append((rel.as_posix(), p))
    return out


def hashed_sections(a, allrows, problems):
    """Trained weights, donor bank, public checkpoints, DeepFilterNet3, Silero VAD, Seed-VC code (needs the files)."""
    large = C.LARGE_DIR
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    L = [f'trained weights (large/weights, both systems, each with the GOP recogniser used in its training; hashed {stamp}):']
    wf = [(f'large/{p.relative_to(large).as_posix()}', p) for p in sorted((large / 'weights').rglob('*')) if p.is_file()]
    if not wf:
        problems.append(f'no trained weights under {large / "weights"} (P2_LARGE_DIR)')
    for s, n, h in hash_files(wf):
        L.append(f'  {s}   {h}   {n}')
        allrows.append(('weights', s, n, h))
    for folder, who in BANKS:
        L += ['', f'donor bank of the {who} (large/{folder}):']
        bt = [(f'large/{folder}/{f}', large / folder / f) for f in BANK_TABLES if (large / folder / f).is_file()]
        if len(bt) < len(BANK_TABLES):
            problems.append(f'large/{folder}: donor-bank tables NOT FOUND (P2_LARGE_DIR)')
        for s, n, h in hash_files(bt):
            L.append(f'  {s}   {h}   {n}')
            allrows.append((folder, s, n, h))
        for sub in ('clips', 'raw'):
            fs = [(f'large/{folder}/{sub}/{p.name}', p)
                  for p in sorted((large / folder / sub).glob('*')) if p.is_file()]
            rows = hash_files(fs)
            allrows += [(f'{folder}/{sub}', *r) for r in rows]
            L.append(f'  large/{folder}/{sub}/ ({len(rows)} files, {sum(r[1] for r in rows)} bytes)'
                     f'   digest {digest(rows)}')
    L += ['  every large/ file is also listed with its SHA-256 and S3 object version in large_files.tsv', '']

    L += ['public checkpoints (pinned revisions from include/config.py; file SHA-256, bytes):']
    for name, use in PUBLIC.items():
        repo, rev, _files, lic = C.HF[name]
        rows = hash_files(model_files(name))
        if not rows:
            problems.append(f'models/{name}: NOT FOUND (P2_MODELS_DIR)')
        allrows += [(name, *r) for r in rows]
        rec = recorded_revision(name)
        note = f'; download record on disk: {rec}' + ('' if rec == rev else '  MISMATCH') if rec else ''
        if rec and rec != rev:
            problems.append(f'models/{name}: downloaded revision {rec} is not the pinned {rev}')
        L.append(f'  {repo} @ {rev} ({lic}) -> models/{name}: {use}{note}')
        L.append(f'    digest {digest(rows)} ({len(rows)} files)')
        for s, n, h in rows:
            if n >= 1 << 20 or s.endswith(('config.json', '.yaml', '.ini')):
                L.append(f'    {h}  {n:>11}  {s}')
    df = Path(a.df_dir)
    rows = hash_files([(f'DeepFilterNet3/{p.relative_to(df).as_posix()}', p) for p in sorted(df.rglob('*'))
                       if p.is_file() and p.suffix != '.log']) if df.is_dir() else []
    allrows += [('deepfilternet3', *r) for r in rows]
    L.append(f'  DeepFilterNet3 (deepfilternet 0.5.6, {C.DF_MODEL_NAME}; fetched by the package, pinned by hash): step 0 '
             'enrollment denoising' + ('' if rows else '  NOT FOUND'))
    if not rows:
        problems.append(f'DeepFilterNet3 NOT FOUND in {df} (--df-dir)')
    for s, n, h in rows:
        want = C.DF_CHECKPOINT_SHA256.get(s.split('/', 1)[1])
        L.append(f'    {h}  {n:>11}  {s}' + ('' if want is None else ('  (= config.py)' if want == h else '  MISMATCH config.py')))
        if want is not None and want != h:
            problems.append(f'{s}: differs from DF_CHECKPOINT_SHA256 in include/config.py')
    sd = Path(a.silero_dir) if a.silero_dir else None
    if sd is None:
        import importlib.util
        spec = importlib.util.find_spec('silero_vad')
        sd = Path(spec.origin).parent if spec and spec.origin else None
    rows = hash_files([(f'silero_vad/data/{p.name}', p) for p in sorted((sd / 'data').glob('*'))
                       if p.is_file() and p.suffix in ('.jit', '.onnx')]) if sd and (sd / 'data').is_dir() else []
    allrows += [('silero_vad', *r) for r in rows]
    L.append(f'  Silero VAD {C.SILERO_VAD_VERSION} (pip package silero-vad=={C.SILERO_VAD_VERSION}; load_silero_vad() loads '
             'silero_vad.jit): step 6 smooth join' + ('' if rows else '  NOT FOUND'))
    if not rows:
        problems.append('Silero VAD NOT FOUND: run in the environment of the system, or pass --silero-dir / P2_SILERO_PKG')
    L += [f'    {h}  {n:>11}  {s}' for s, n, h in rows]
    head, dirty = git_commit(C.SEEDVC_CODE)
    L += [f'  Seed-VC code {C.SEEDVC_CODE_REPO} @ {C.SEEDVC_CODE_COMMIT} (config.py); checked-out HEAD {head}'
          + ('' if head == C.SEEDVC_CODE_COMMIT else '  MISMATCH') + ('  (local changes!)' if dirty else ''),
          f'  OmniVoice package {C.OMNIVOICE_VERSION}; every other package pinned in requirements*.txt', '']
    if head != C.SEEDVC_CODE_COMMIT or dirty:
        problems.append(f'Seed-VC code at {C.SEEDVC_CODE}: HEAD {head}' + (' with local changes' if dirty else '')
                        + f', pinned {C.SEEDVC_CODE_COMMIT}')
    L += ['other public models of include/config.py (training / evaluation only, not loaded by either scored system):']
    for name, (repo, rev, _f, lic) in C.HF.items():
        if name not in PUBLIC:
            L.append(f'  {repo} @ {rev} ({lic})')
    return L + ['']


def commands():
    t = OUR_TEAM
    return [
        f'{COMMANDS} (run from the repository root, the folder that holds part1/ ... part4/; relative paths resolve '
        'against it; one output per input, no selection; existing outputs are never regenerated):',
        f'  inputs (CPU): bash part2/scripts/prepare_inputs.sh --inputs <released>/part2 --own-team {t} '
        '--out scratch/part2/items.csv --report scratch/part2/prepare_report.json',
        '    items.csv: key, enrollment, enroll_lang, text, lang [, out]; one item per pooled speaker x reference sentence of '
        'every other team (our own speakers are left out: PS "every pooled speaker except your own"); key = the pooled '
        'item id team_id/item_id; no transcript, no gender: the system transcribes the enrollment itself',
        '  final (ours): bash part2/scripts/run_inference.sh --batch scratch/part2/items.csv --out-dir outputs/part2/final '
        '--system final [--part J --parts N]',
        f'    seed: P2_SEED={C.SEED} (seed_everything); item seed seed_for(key) = int(sha1("{C.SEED}|key")[:8], 16), chunk i '
        'uses seed_for(key) + i (generation and room tone); seed_everything(seed) before each Seed-VC conversion; '
        'cuDNN determinism flags off',
        f'    settings (include/config.py): OmniVoice {C.NUM_STEP} steps, denoise token {C.DENOISE_FLAG}, adapter blend-back '
        f'{C.ADAPTER_BETA}; Seed-VC {C.SEEDVC_STEPS} steps, CFG {C.SEEDVC_CFG}; prompt parts <= {C.PART_MAX_S} s',
        '  zero_shot (the PS Part 2 baseline, k2-fsa/OmniVoice above, nothing trained): base OmniVoice cloning the '
        'ORIGINAL enrollment; voice-prompt text = the automatic transcript of that enrollment (src/inference/'
        'transcript.py: indic-transcribe-flex for hi / ta, whisper-large-v3 for en; never an input); '
        f'{C.NUM_STEP} steps, denoise token {C.DENOISE_FLAG}; one generation per item',
        '    command: bash part2/scripts/run_baseline.sh --batch scratch/part2/items.csv --out-dir outputs/part2/zero_shot '
        '[--part J --parts N] (= python -m src.inference.baseline_cli; the same items.csv as final)',
        f'    seed: P2_SEED={C.SEED} (seed_everything); torch.manual_seed(seed_for(key)) before each item',
        '  completeness (CPU), for S in final and zero_shot: bash part2/scripts/check_outputs.sh --batch '
        'scratch/part2/items.csv --out-dir outputs/part2/$S --manifest scratch/part2/manifest_$S.csv (every item exactly '
        'one readable, non-silent 24 kHz 16-bit mono WAV)',
        '  Part 1 voice (30 held-out Bhojpuri sentences in the voice of the part1_speaker): bash '
        'part2/scripts/prepare_part1_voice.sh --sentences <released pooled Part 1 held-out sentences> --speakers '
        f'<released>/part2 --seed <released seed> --own-team {t} --out scratch/part1_voice/items.csv --report '
        'scratch/part1_voice/report.json (PS Appendix A part1_sentences, m = 30, our own sentences included, and '
        'part1_speaker, m = 1), then for SYS in final and voice_gain_baseline: bash part2/scripts/run_inference.sh '
        '--batch scratch/part1_voice/items.csv --out-dir outputs/part1/voice/$SYS --system $SYS [--part J --parts N] and '
        'bash part2/scripts/check_outputs.sh --batch scratch/part1_voice/items.csv --out-dir outputs/part1/voice/$SYS '
        '(lang = bho, the same seeds); voice_gain_baseline = the voice-gain baseline: Bhojpuri training data from the '
        'Part 1 baseline manifest',
        '  PS scoring of the locked outputs (after the answers are released), E="bash part2/scripts/run_evaluation.sh '
        'ps_score": $E items --items scratch/part2/items.csv --answers <released answers> --out '
        'scratch/part2/ps/items_ps.csv; $E measure --items scratch/part2/ps/items_ps.csv --out scratch/part2/ps --system '
        'final=outputs/part2/final --system zero_shot=outputs/part2/zero_shot [--part J --parts N]; $E aggregate '
        '--items scratch/part2/ps/items_ps.csv --out scratch/part2/ps --seed <released seed>', '']


def check_large(allrows, problems):
    """Every hashed large/ file = its row in large_files.tsv (what fetch_large_files.py restores), and no row unhashed."""
    tsv = C.FINAL / 'large_files.tsv'
    if not tsv.is_file():
        problems.append('large_files.tsv not found: the large/ hashes are not checked against it')
        return
    with open(tsv, encoding='utf-8', newline='') as f:
        want = {r['path']: r['sha256'] for r in csv.DictReader(f, delimiter='\t')}
    have = {s: h for _g, s, _n, h in allrows if s.startswith('large/')}
    diff = sorted(s for s, h in have.items() if want.get(s) != h)
    gone = sorted(set(want) - set(have))
    for what, xs in (('hashed but missing or different in large_files.tsv', diff),
                     ('in large_files.tsv but not hashed', gone)):
        if xs:
            problems.append(f'{len(xs)} large/ files {what}: ' + ', '.join(xs[:5]) + (' ...' if len(xs) > 5 else ''))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(C.FINAL / 'freeze_part2.txt'))
    ap.add_argument('--df-dir', default=C.DF_MODEL_DIR or str(Path.home() / '.cache' / 'DeepFilterNet' / C.DF_MODEL_NAME))
    ap.add_argument('--silero-dir', default=os.environ.get('P2_SILERO_PKG'))
    ap.add_argument('--weights-note', default=SHIPPED)
    ap.add_argument('--refresh', action='store_true')
    a = ap.parse_args()
    out = Path(a.out)
    tsv = out.with_name(f'{out.stem}_files.tsv')
    allrows, problems = [], []
    head = ['# Part 2 freeze record: the Part 2 section of the team freeze.txt at the repository root (written by '
            'part2/tools/freeze_hashes.py; file paths are relative to part2/, commands run from the repository root).',
            f'# Shipped weights (large/weights): {a.weights_note}.',
            '# SHA-256 everywhere; a digest = SHA-256 of the sorted "path<TAB>sha256" lines of its files '
            f'(every file: {tsv.name}).', '']

    cf = hash_files(code_files(C.FINAL))
    allrows += [('code', *r) for r in cf]
    code = ['code:', '  commit: the commit named at the top of ../freeze.txt (part2/ has no history of its own)',
            f'  content digest of the Part 2 source folder ({len(cf)} files: what git tracks in part2/, without this '
            f'record and {tsv.name}): {digest(cf)}', '']

    if a.refresh:
        old = out.read_text(encoding='utf-8').splitlines()
        i = next(k for k, line in enumerate(old) if line.startswith(HASHED))
        j = next(k for k, line in enumerate(old) if line.startswith(COMMANDS))
        hashed = old[i:j]
        with open(tsv, encoding='utf-8', newline='') as f:
            allrows += [(g, s, int(n), h) for g, s, n, h in csv.reader(f, delimiter='\t') if g not in ('group', 'code')]
        problems += [f'kept from the last full run: {line.strip()}' for line in hashed if any(m in line for m in MARKS)]
    else:
        hashed = hashed_sections(a, allrows, problems)
    check_large(allrows, problems)

    out.write_text('\n'.join(head + code + hashed + commands()) + '\n', encoding='utf-8')
    with open(tsv, 'w', encoding='utf-8') as f:
        f.write('group\tpath\tbytes\tsha256\n')
        for g, s, n, h in allrows:
            f.write(f'{g}\t{s}\t{n}\t{h}\n')
    print(f'{len(allrows)} files hashed or kept -> {out}, {tsv}')
    for p in problems:
        print(f'PROBLEM: {p}')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
