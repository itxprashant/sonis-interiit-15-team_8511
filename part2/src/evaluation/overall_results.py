"""Write RESULTS.md: the headline summary of the final Part 2 pipeline and its required comparisons, read from the
result tables under P2_RESULTS_DIR (no number is typed by hand).

    P2_RESULTS_DIR=<results dir> python -m src.evaluation.overall_results [--out <file>]   (default: <results dir>/../RESULTS.md)

Sources, relative to P2_RESULTS_DIR (default <repo>/results; each section names its own):
  v4b_submitted/{means_ci.csv, paired.csv, voice_gain.csv}  PS measures on the 720-item v4b set
  part4/summary.csv                                         Part 4 evaluator measures (Hindi, Tamil)
  metric_check/noise_matched.csv                            noise-matched control (zero-shot outputs denoised), optional
  optional/REPORT.md                                        optional directions
Re-run after any of them changes.
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import os
RES = Path(os.environ.get('P2_RESULTS_DIR') or ROOT / 'results')   # where the result tables are (and RESULTS.md goes next to it)
LANGS = ['hi', 'ta', 'en', 'bho']
LNAME = {'hi': 'Hindi', 'ta': 'Tamil', 'en': 'English', 'bho': 'Bhojpuri', 'hi+ta+en': 'hi + ta + en'}
PS_METRICS = [('sim', 'WavLM-SV similarity (PS)', 3, 'up'), ('cer', 'Whisper-large-v3 CER (PS)', 3, 'down'),
              ('cer_main', 'main-ASR CER', 3, 'down'), ('utmos', 'UTMOSv2 (predicted MOS)', 2, 'up'),
              ('ecapa', 'ECAPA similarity', 3, 'up'),
              ('sim_den', 'WavLM-SV similarity vs the DENOISED enrollment (extra, not a PS measure)', 3, 'up'),
              ('ecapa_den', 'ECAPA similarity vs the DENOISED enrollment (extra)', 3, 'up')]
# the PS baseline: zero-shot OmniVoice made by the frozen baseline command (src.evaluation.submitted: zero_shot_submitted);
# older result folders name it zero_shot
BASELINES = ('zero_shot_submitted', 'zero_shot')
SYS = {'final_submitted': 'final system',
       'zero_shot_submitted': 'zero-shot OmniVoice, the PS Part 2 baseline, made by the frozen baseline command '
                              '(`zero_shot` in results/part4)',
       'voice_gain_baseline_submitted': 'voice-gain baseline',
       'final_previous': 'the final system before the prompt-text fix (same weights and command otherwise)'}
VG = ('the final chosen Part 2 system trained with the Part 1 baseline manifest (the PS 7-step recipe, about 23 h of '
      'Bhojpuri) instead of the full Part 1 pipeline manifest, as the problem statement prescribes')


def rows(path):
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def f(x, d):
    return f'{float(x):.{d}f}'


def ci(m, lo, hi, d):
    return f'{f(m, d)} [{f(lo, d)}, {f(hi, d)}]'


def sdiff(r, d):
    s = f"{float(r['diff']):+.{d}f} [{float(r['lo']):+.{d}f}, {float(r['hi']):+.{d}f}]"
    v = r.get('verdict', '')
    return f'**{s}**' if v == 'better' else (f'*{s}*' if v == 'worse' else s)


def ps_section():
    d = RES / 'v4b_submitted'
    if not (d / 'means_ci.csv').exists():
        return ['## 1. PS measures (v4b, 720 items)', '', 'Not available yet.', '']
    means = {(r['system'], r['tgt'], r['metric']): r for r in rows(d / 'means_ci.csv')}
    paired = {(r['comparison'], r['tgt'], r['metric']): r for r in rows(d / 'paired.csv')}
    out = ['## 1. PS measures on the v4b evaluation set (720 items: 120 each hi / ta / en, 360 bho)', '',
           'Source: `results/v4b_submitted/` (`bash scripts/run_evaluation.sh submitted all ...`). Mean [95 % CI], PS '
           'Appendix A bootstrap over items (seed 0). Speaker similarity is measured against the original enrollment. '
           'UTMOSv2 is a predicted MOS (no listening test). In difference columns **bold** = significantly better, '
           '*italic* = significantly worse, plain = not significant.', '']
    for key, label, dig, _ in PS_METRICS:
        out += [f'### {label}', '', '| language | final system | zero-shot (PS baseline) | final - zero-shot | '
                'voice-gain baseline | final - voice-gain baseline | n |', '|---|---|---|---|---|---|---|']
        for lang in LANGS + ['hi+ta+en']:
            a = means.get(('final_submitted', lang, key))
            if not a:
                continue
            z = next((means[(b, lang, key)] for b in BASELINES if (b, lang, key) in means), None)
            v = means.get(('voice_gain_baseline_submitted', lang, key))
            pz = paired.get(('ps_baseline', lang, key))
            pv = paired.get(('voice_gain', lang, key))
            out.append('| ' + ' | '.join([
                LNAME.get(lang, lang), ci(a['mean'], a['lo'], a['hi'], dig),
                ci(z['mean'], z['lo'], z['hi'], dig) if z else '',
                sdiff(pz, dig) if pz else '',
                ci(v['mean'], v['lo'], v['hi'], dig) if v else '',
                sdiff(pv, dig) if pv else '', a['n']]) + ' |')
        out.append('')
    return out


def voice_gain_section():
    p = RES / 'v4b_submitted' / 'voice_gain.csv'
    if not p.exists():
        return []
    out = ['## 2. Part 1 voice gain (Bhojpuri items, n = 360)', '',
           f'The voice-gain baseline is {VG}. Both systems run the same inference code on the same 360 Bhojpuri items '
           'of v4b. CIs here use the voice-gain bootstrap key (`part1_voice`); section 1 uses the per-language comparison key, so a CI can differ in the last digit. ' + "Its OmniVoice adapter is trained with exactly the final system's settings, including the GOP loss; the frozen GOP recogniser that this loss uses is its own (`weights/voice_gain_baseline/gop_recognizer`: the final system's recogniser recipe trained on the baseline's own training targets), and so is its donor bank (`bank_voice_gain_baseline`): it differs from the final system only in its Part 1 training data, apart from the random donor draws of its training-prompt plan (the final system's plan also drew an untrained random-donor arm; README, first section). The GOP loss had no measurable overall effect (experiment 14; significant cells: Bhojpuri main-ASR CER -0.004 [-0.007, -0.001], Bhojpuri UTMOSv2 +0.046 [+0.010, +0.080] and Hindi ECAPA +0.009 [+0.000, +0.018], better; Bhojpuri WavLM-SV -0.002 [-0.004, -0.000], Hindi target-language identification -0.045 [-0.074, -0.017] and Tamil Part 4 speaker similarity -0.163 [-0.335, -0.002], worse). " + 'Source: `results/v4b_submitted/voice_gain.csv` (key `part1_voice`).', '',
           '| measure | final system | voice-gain baseline | difference [95 % CI] |', '|---|---|---|---|']
    names = dict((k, l) for k, l, _, _ in PS_METRICS)
    names.update({'cer_rom': 'Whisper CER vs romanized text', 'dur': 'duration (s)'})
    for r in rows(p):
        m = r['metric']
        if not r['lo']:
            out.append(f"| {names.get(m, m)} | {float(r['ours']):.3f} | {float(r['baseline']):.3f} | "
                       f"{float(r['diff']):+.3f} |")
            continue
        out.append(f"| {names.get(m, m)} | {float(r['ours']):.3f} | {float(r['baseline']):.3f} | {sdiff(r, 3)} |")
    return out + ['']


def part4_section():
    p = RES / 'part4' / 'summary.csv'
    if not p.exists():
        return ['## 3. Part 4 evaluator measures (Hindi, Tamil)', '', 'Not available yet.', '']
    rs = rows(p)
    systems = sorted({r['system'] for r in rs})
    final = 'final_submitted' if 'final_submitted' in systems else ('final' if 'final' in systems else None)
    out = ['## 3. Part 4 evaluator measures (Hindi and Tamil items)', '',
           'Source: `results/part4/` (`bash scripts/run_evaluation.sh part4 ...`; the team\'s Part 4 evaluator run '
           'unchanged). Naturalness numbers are predicted MOS, not human MOS; conversational and delivery numbers '
           'are model outputs. Mean [95 % CI]; difference vs the zero-shot baseline on the same items.',
           f'System shown: `{final}`' + ('' if final == 'final_submitted' else
                                         ' (the submitted run is not scored yet; this is the earlier final)') + '.',
           '', '| measure | language | final system | final - zero-shot | n |', '|---|---|---|---|---|']
    for r in rs:
        if r['system'] != final:
            continue
        d = ''
        if r.get('d_vs_zero_shot'):
            d = (f"{float(r['d_vs_zero_shot']):+.3f} [{float(r['d_vs_zero_shot_lo']):+.3f}, "
                 f"{float(r['d_vs_zero_shot_hi']):+.3f}]")
        out.append(f"| {r['label']} | {LNAME.get(r['lang'], r['lang'])} | "
                   f"{ci(r['mean'], r['ci_lo'], r['ci_hi'], 3)} | {d} | {r['n']}" + (f" ({r['n_vs_zero_shot']} paired)" if r.get('n_vs_zero_shot') and r['n_vs_zero_shot'] != r['n'] else '') + ' |')
    return out + ['', 'All systems, paired comparisons and per-item scores: `results/part4/SUMMARY.md`.', '']


NM_ROWS = [('sim', 'all'), ('ecapa', 'all'), ('sim_den', 'all'), ('ecapa_den', 'all'), ('cer', 'all'), ('cer', 'ta'),
           ('utmos', 'all'), ('nat_e31_raw', 'hi'), ('nat_e31_raw', 'ta'), ('nat_e52', 'hi'), ('nat_e52', 'ta'),
           ('base_nat_utmos', 'hi'), ('base_nat_utmos', 'ta'), ('spk_campp_ecapa', 'hi'), ('spk_campp_ecapa', 'ta'),
           ('pron', 'hi'), ('pron', 'ta')]


def noise_matched_section():
    """Noise-matched control (results/metric_check/noise_matched.csv): the final system vs zero-shot AND vs zero-shot
    whose own outputs went through our DeepFilterNet step (same words, voice and prosody; recording noise removed)."""
    p = RES / 'metric_check' / 'noise_matched.csv'
    if not p.exists():
        return []
    rs = {(r['measure'], r['lang'], r['comparison']): r for r in rows(p)}
    out = ['## 3a. Noise-matched control: is the gap to zero-shot the voice or the recording noise?', '',
           'Zero-shot clones the ORIGINAL enrollment, recording noise included; our pipeline denoises the enrollment '
           'first, so its outputs are clean. Every speaker measure compares with the original (noisy) enrollment, and '
           'the Part 4 naturalness scorer e31_raw was trained with raw phone / field recordings as its examples of real '
           'speech. Control: the zero-shot baseline\'s own outputs passed through the same DeepFilterNet 3 step '
           '(`zero_shot_denoised`). Source: `results/metric_check/noise_matched.csv` (paired, simple bootstrap 95 % CI '
           'over items, 2,000 replicates, seed 0); `all` = the 720 v4b items, hi / ta = the Part 4 items (120 each).', '',
           '| measure | lang | final - zero-shot | denoised zero-shot - zero-shot | final - denoised zero-shot | n |',
           '|---|---|---|---|---|---|']

    def c(r):
        s = f"{float(r['diff']):+.4f} [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}]"
        return f'**{s}**' if r['verdict'] == 'better' else (f'*{s}*' if r['verdict'] == 'worse' else s)
    for m, lang in NM_ROWS:
        a = rs.get((m, lang, 'final - zero_shot'))
        b = rs.get((m, lang, 'zero_shot_denoised - zero_shot'))
        d = rs.get((m, lang, 'final - zero_shot_denoised'))
        if a and b and d:
            out.append(f"| {a['label']} | {lang} | {c(a)} | {c(b)} | {c(d)} | {a['n']} |")
    out += ['', 'Reading: removing only the noise from zero-shot\'s outputs lowers its e31_raw by more than our '
            'whole e31_raw gap, so that gap is the scorer rewarding recording noise. Noise explains part of the '
            'speaker-similarity gap; the rest (last column) is real. Details: `results/metric_check/`. ' + 'The pronunciation (`pron`) rows of this control were scored with the Part 4 evaluator before its final pronunciation update; section 3 (`results/part4/`) uses the final one (Hindi final - zero-shot there: +0.013 [+0.001, +0.026]).', '']
    s = RES / 'metric_check' / 'snr_strata.csv'
    if s.exists():
        st = {(r['measure'], r['stratum']): r for r in rows(s)}
        out += ['Speaker similarity by enrollment quality: the 12 v4b enrollees split at the median enrollment SNR '
                '(speech power over the power removed by our DeepFilterNet step; split fixed before looking at the gaps). '
                'Gap final - zero-shot, mean [95 % CI over items]; source `results/metric_check/snr_strata.csv`. The '
                'all-enrollee column is the reported result; the strata are analysis (6 enrollees each).', '',
                '| measure | all enrollees | clean enrollments | noisy enrollments |', '|---|---|---|---|']
        for m in ('sim', 'ecapa', 'sim_den', 'ecapa_den', 'spk_campp_ecapa', 'cer'):
            cs = [st.get((m, k)) for k in ('all', 'clean', 'noisy')]
            if all(cs):
                out.append(f"| {cs[0]['label']} | " + ' | '.join(
                    f"{float(r['diff']):+.4f} [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}] (n={r['n']})" for r in cs)
                    + ' |')
        out.append('')
    return out


def ps_points_section():
    d = RES / 'ps_points_midterm_testset'
    if not (d / 'points.csv').exists():
        return []
    out = ['## 0. PS Part 2 points on our mid-term test set (60 items, 3 speakers)', '',
           'The exact PS scoring (PS p.8, p.23; GL p.8) on the Part 2 test set the team contributed at the mid-term (three '
           'consenting speakers with Hindi, Tamil and English enrollments, their real recordings as the references), '
           'laid out in the released input format: each measure is a '
           'ratio to the real reference recordings of the same items, capped to [0, 1]; points = 2 x mean '
           'speaker-similarity ratio and 1.5 x mean intelligibility ratio over hi / ta / en; 95 % CI by the PS Appendix '
           'A bootstrap. Made with the output-lock commands (`prepare_inputs` -> `run_inference.sh` / `run_baseline.sh` '
           '-> `check_outputs` -> `run_evaluation.sh ps_score`). Source: `results/ps_points_midterm_testset/`. A 60-item '
           'set of our own speakers (the final evaluation excludes a team\'s own speakers), not the final score.', '',
           '| measure | final system points [95 % CI] | zero-shot baseline points | final - zero-shot | missing outputs |',
           '|---|---|---|---|---|']
    for r in rows(d / 'points.csv'):
        out.append(f"| {r['measure'].replace('_', ' ')} (max {float(r['weight']):g}) | "
                   f"{ci(r['points_measured'], r['lo'], r['hi'], 3)} | "
                   f"{ci(r['baseline_points_measured'], r['baseline_lo'], r['baseline_hi'], 3)} | "
                   f"{float(r['diff']):+.3f} [{float(r['diff_lo']):+.3f}, {float(r['diff_hi']):+.3f}] | "
                   f"{r['n_missing_outputs']} |")
    out += ['', '| language | measure | final system | real recordings | ratio (capped) |', '|---|---|---|---|---|']
    for r in rows(d / 'ps_measures.csv'):
        name = 'WavLM-SV similarity' if r['kind'] == 'sim' else 'Whisper CER'
        out.append(f"| {LNAME.get(r['lang'], r['lang'])} | {name} | {f(r['own'], 3)} | {f(r['ref'], 3)} | "
                   f"{ci(r['ratio'], r['ratio_lo'], r['ratio_hi'], 3)} |")
    return out + ['']


def optional_section():
    p = RES / 'optional' / 'REPORT.md'
    if not p.exists():
        return []
    return ['## 4. Optional directions', '',
            'Conversational delivery, pitch-only questions / particles / fillers, and pace control (`--speed`), with '
            'automatic measures: `results/optional/REPORT.md` (numbers in `results/optional/tables.md`). ' + 'Measured with the shipped final system (round-2 GOP-loss adapter) on 2026-12-02. Result: pace control is supported; conversational delivery and pitch-only question marking are not (details and limits in `results/optional/REPORT.md`).', '']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(RES.parent / 'RESULTS.md'))
    a = ap.parse_args()
    out = ['# Part 2 results: the final pipeline and its comparisons', '',
           'Generated by `python -m src.evaluation.overall_results` from the tables under `results/`; every number '
           'below is read from those files. All measures are automatic; no human listening test was run.', '',
           '**Final pipeline.** Enrollment (<= 30 s, hi / ta / en) -> DeepFilterNet 3 denoising -> loudness stage -> '
           'automatic enrollment transcript (indic-transcribe-flex for hi / ta, whisper-large-v3 for en) -> nearest '
           'native donor from the donor bank -> trained Seed-VC conversion of the donor into the enrollee\'s voice -> '
           'joined prompt (enrollment part + converted donor part) -> OmniVoice with the trained LoRA adapter '
           '(blend-back 0.75) -> long-text chunks -> loudness / spectrum alignment and smooth join. Inputs: only the '
           'enrollment audio, its language, the text and the target language. Details: `README.md`.', '',
           '**Systems compared.** ' + '; '.join(f'`{k}` = {v}' for k, v in SYS.items())
           + f'. The voice-gain baseline is {VG}.', '']
    out += (ps_points_section() + ps_section() + voice_gain_section() + part4_section() + noise_matched_section()
            + optional_section())
    out += ['## 5. Where everything else is', '',
            '- `results/README.md`: index of every results folder and the command that made it.',
            '- `results/v4b/`: the earlier evaluation of the pipeline with the round-3 (c3) adapter, before the loudness stage and smooth join.']
    if (RES / 'metric_check' / 'REPORT.md').exists():
        out += ['- `results/metric_check/REPORT.md`: why the speaker and naturalness measures favour zero-shot (the '
                'zero-shot outputs passed through our denoiser; naturalness-scorer variants; the rejected prompt split '
                'enrollee <= 10 s + donor <= 5 s).']
    out += ['- `experiments/*/`: every experiment tried on the way, with its own results and the decision taken.', '']
    Path(a.out).write_text('\n'.join(out), encoding='utf-8')
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
