"""Submit one logical B1 joint stage or its checkpoint continuation from the cluster."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def command(*args):
    return subprocess.check_output([str(x) for x in args], text=True).strip()


def submit(work, stage, dependency, step, retry_failed=False):
    folder = work / stage
    folder.mkdir(parents=True, exist_ok=True)
    tag = folder / f"submit_{step}.job"
    name = "b1j_" + stage
    with (work / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "done.json").exists():
            return "Complete"
        if tag.is_file():
            recorded = tag.read_text().strip()
            if not retry_failed:
                return recorded
            prev = json.loads(command(os.environ["STATUS"], "-xf", "-F", "json", recorded))["Jobs"][recorded]
            if prev["job_state"] != "F" or int(prev["Exit_status"]) == 0:
                return recorded
        if stage.endswith("_eval") and not (work / "eval/cases.json").is_file():
            raise FileNotFoundError("Missing listening evaluation manifest")
        if stage in ("smoke", "stage2", "stage1_eval"):
            finished = json.loads((work / "stage1/done.json").read_text())
            if finished["coverage"] != [42462, 42462] or not (work / "stage1/planner.pt").is_file():
                raise ValueError("Incomplete full-data planner")
        if stage == "stage2":
            smoke = json.loads((work / "smoke/done.json").read_text())
            if not smoke["stage1_handoff"] or smoke["signature"]["stage1_sha256"] != finished["artifact_sha256"]:
                raise ValueError("Missing real-gradient witness for the Stage 1 checkpoint")
        if stage == "stage2_eval" and not (work / "stage2/done.json").is_file():
            raise ValueError("Missing final jointly trained checkpoint")
        # If submit succeeded before a previous process could record the ID, reattach it.
        job = None
        for existing in command("qselect", "-u", os.environ["USER"], "-N", name).splitlines():
            info = json.loads(command(os.environ["STATUS"], "-xf", "-F", "json", existing))["Jobs"][existing]
            env = info.get("Variable_List", {})
            if env.get("JOINT_WORK") == str(work) and str(env.get("JOINT_PARENT_STEP", "0")) == str(step):
                job = existing
                break
        if not job:
            if stage.endswith("_eval"):
                script = work / "code/job_b1_joint_eval.sh"
                env = f"JOINT_WORK={work},JOINT_EVAL_STAGE={stage.split('_')[0]}"
            else:
                script = work / "code/job_b1_joint.sh"
                env = f"JOINT_WORK={work},JOINT_STAGE={stage},JOINT_PARENT_STEP={step}"
            args = [os.environ["SUBMIT"], "-q", os.environ["QUEUE"], "-N", name, "-o", work / "logs", "-v", env]
            if dependency:
                args += ["-W", f"depend=afterok:{dependency}"]
            if stage in ("smoke", "smoke_init"):
                args += ["-l", "walltime=00:35:00"]
            job = command(*args, script)
        tmp = tag.with_suffix(".tmp")
        tmp.write_text(job+"\n")
        tmp.replace(tag)
        with (work / "submissions.jsonl").open("a") as f:
            print(json.dumps(dict(time=time.time(), stage=stage, step=step, after=dependency, job=job)), file=f)
        return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("stage", choices=("stage1", "stage2", "smoke", "smoke_init", "stage1_eval", "stage2_eval"))
    parser.add_argument("--after")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    print(submit(work, args.stage, args.after, args.step, args.retry_failed))
    # The handoff test and the planner-only listening evaluation are independent
    # consumers of the same, completed Stage 1 artifact.
    if args.stage == "smoke":
        print("Stage 1 audio evaluation", submit(work, "stage1_eval", args.after, 0), file=sys.stderr)
