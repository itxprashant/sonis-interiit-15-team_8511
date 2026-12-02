"""Would one call per sentence stream without a stall? (exploratory; no rule)

    python -m eval.experiments.prosody_research.stream_check <run>/out S4X42pm StW331pk ...

On the 15-25 s messages of a sentence arm: playback starts when the first call is done; call k must be done before
playback reaches it. Each call's audio is taken as its grid's frames (25 a second; a carried phrase and its hold left
out) and the plan's pause after it is added; the generation times are the job's own (one GPU, one request at a time).
Reports, per arm, the messages that would stall and the smallest and median margin of their tightest call."""
import statistics
import sys

from eval.experiments.prosody_research.measure import Run


def main(out, *arms):
    run = Run(out)
    for arm in arms:
        margins, stalls, n = [], 0, 0
        for rid, req in run.requests.items():
            if req.get("arm") != arm or req["kind"] != "reply" or run.cases[req["case"]]["kind"] != "medium":
                continue
            calls = ((run.tts.get(rid) or {}).get("grid") or {}).get("sentences") or []
            if len(calls) < 2:
                continue
            segs = req["segments"]
            n += 1
            done, play = 0.0, None
            worst = None
            for k, m in enumerate(calls):
                done += m["generation_seconds"]
                if k == 0:
                    play = done
                else:
                    margin = play - done            # > 0: ready before playback reaches it
                    worst = margin if worst is None else min(worst, margin)
                carried = m.get("carried_frames") or 0
                hold = 0
                if carried:                          # the hold after the carried phrase: the first hold in that call's grid
                    h = next((x for x in m["holds"] if x), None)
                    hold = (h[1] - h[0]) if h else 0
                seconds = (m["frames"] - carried - hold) / 25.0
                play += seconds + (segs[m["phrases"][-1]].get("pause_after_s") or 0.0)
            margins.append(worst)
            stalls += worst < 0
        if n:
            print(f"{out.split('/')[-2]} {arm}: {n} messages; stalls {stalls}; worst margin min {min(margins):+.2f} s, median {statistics.median(margins):+.2f} s")

if __name__ == "__main__":
    main(*sys.argv[1:])
