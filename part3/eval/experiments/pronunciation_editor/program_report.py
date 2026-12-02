"""Audit joint residual experiments and compare the same fixed source repairs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import plans
from frontend.experiments.pronunciation_editor.incumbent import choose as incumbent_pick
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.program_residual import load_tasks
from frontend.experiments.pronunciation_editor.train import ARMS, schedule
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import request_hash, sha
from shared.paths import ROOT

from .order_report import summarize as order_report
from .report import paired_interval, prediction, report


def source_fixes(row, fallback):
    """The existing complete-currency/ordinal priority; no target inspection."""
    lattice = plans(row["text"], row["lang"])
    if fallback not in lattice:
        raise ValueError("raw program must already be legal; fixes cannot hide invalid output")
    complete = [p for p in lattice if p["operation"] in ("MONEY", "ORDINAL")]
    return max(complete, key=lambda p:p["end"]-p["start"]) if complete else fallback


def check_history(history, best, config, baseline, selected):
    """Reject missing step zero, selective checkpoints and later tie selection."""
    evaluations = [r for r in history if "validation" in r]
    expected = sorted({0, config["steps"], *range(config["eval_every"], config["steps"]+1, config["eval_every"])})
    if [r["step"] for r in evaluations] != expected or evaluations[0]["validation"] != baseline:
        raise ValueError("complete evaluation schedule including the frozen policy required")
    for row in evaluations:
        if set(row["validation"]) != set(baseline):
            raise ValueError("both full tasks required at every selection step")
        for task, result in row["validation"].items():
            value = result["slices"]["all"]
            if (value["n"] != baseline[task]["slices"]["all"]["n"]
                    or not 0 <= value["complete_edit"] <= value["n"]
                    or value["accuracy"] != value["complete_edit"]/value["n"]):
                raise ValueError("unchanged complete selection cohorts required")
        macro = sum(r["slices"]["all"]["accuracy"] for r in row["validation"].values())/len(baseline)
        if row["macro_accuracy"] != macro:
            raise ValueError("selection must weight the tasks equally")
    winner = max(evaluations, key=lambda r:r["macro_accuracy"])
    if best != {"step": winner["step"], "macro_accuracy": winner["macro_accuracy"], "reports": winner["validation"]}:
        raise ValueError("earliest best checkpoint including step zero required")
    if best["reports"] != selected:
        raise ValueError("selected predictions differ from the checkpoint reports")
    losses = [r for r in history if "mean_losses" in r]
    expected_losses = sorted({config["steps"], *range(50, config["steps"]+1, 50)})
    if [r["step"] for r in losses] != expected_losses:
        raise ValueError("complete optimization history required")
    for row in losses:
        values = row["mean_losses"]
        if (row["loss_names"] != ["total", "edit_CE", "fact_JS", "operation_JS"]
                or len(values) != 4 or not all(math.isfinite(v) for v in values)):
            raise ValueError("finite declared objectives required")
        total, ce, fact, operation = values
        if (not math.isclose(total, ce+config["consistency_weight"]*(fact+operation)/2, abs_tol=1e-5)
                or (config["consistency_weight"] == 0 and (fact != 0 or operation != 0))):
            raise ValueError("loss differs from the declared consistency ablation")


def audit(run, tasks):
    execution = json.loads((run.parent/"execution.json").read_text())
    manifest = json.loads((run.parent/"manifest.json").read_text())
    if execution["exit_status"] != 0 or not (run/"comparison.json").is_file():
        raise ValueError("successful complete joint training required")
    if sha(run.parent/"code.tar") != manifest["code_archive_sha256"]:
        raise ValueError("training archive changed")
    sources = ("frontend/editor/facts.py", "frontend/editor/model.py", "frontend/editor/residual_program.py",
        "frontend/experiments/pronunciation_editor/prefix_features.py",
        "frontend/experiments/pronunciation_editor/program_choice.py",
        "frontend/experiments/pronunciation_editor/program_residual.py",
        "frontend/experiments/pronunciation_editor/train.py", "frontend/retrieval/constraints.py",
        "frontend/common/reading/verbalisers/english.py", "frontend/common/reading/verbalisers/hindi.py",
        "frontend/common/reading/verbalisers/tamil.py", "eval/experiments/pronunciation_editor/report.py",
        "eval/experiments/pronunciation_editor/order_report.py")
    with tarfile.open(run.parent/"code.tar") as archive:
        for name in sources:
            if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != sha(ROOT/name):
                raise ValueError("frozen source differs: "+name)
    feature_manifest = json.loads((run/"feature_manifest.json").read_text())
    if feature_manifest["source_features_sha256"] != sha(run/"source_features.jsonl"):
        raise ValueError("frozen source features changed")
    rows = {r["id"]:r for task in tasks.values() for split in ("train", "validation")
            for p in task[split] for r in (p["original"], p["mutation"])}
    prepared = read(run/"source_features.jsonl")
    table = {r["id"]:r for r in prepared}
    if len(table) != len(prepared) or set(table) != set(rows):
        raise ValueError("complete same source-feature cohort required")
    metrics = feature_manifest["metrics"]
    forward = metrics["forward_parity"]
    if (not feature_manifest["full_backbone_frozen"] or metrics["rows"] != len(rows)
            or metrics["metadata_poisoning_cells"] != len(tasks)*3
            or forward["rows"] != metrics["batch_size"]
            or not 0 <= forward["maximum_logit_difference"] <= 1e-5):
        raise ValueError("complete source-only frozen-forward checks required")
    for key, features in table.items():
        req = request(rows[key])
        encoding = {k:features[k] for k in ("input_ids", "label_token_ids", "plans")}
        digest = hashlib.sha256(json.dumps(encoding,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        if (req["legal_plans"] != features["plans"] or request_hash(req) != features["request_sha256"]
                or digest != features["encoding_sha256"]):
            raise ValueError("source/prompt/encoding binding changed")
    configs, predictions = {}, {t:{} for t in tasks}
    for name in ("frozen_prefix", *ARMS):
        for task in tasks:
            path = run/(task+"_frozen_prefix.jsonl") if name == "frozen_prefix" else run/name/(task+"_predictions.jsonl")
            values = read(path)
            report(tasks[task]["validation"], values)
            for value in values:
                choices = table[value["id"]]["plans"]
                logits = value["logits"]
                if (len(logits) != len(choices) or not all(math.isfinite(x) for x in logits)
                        or value["pick"] != max(range(len(logits)),key=logits.__getitem__)
                        or value["plan"] != choices[value["pick"]]
                        or value["spoken"] != prediction(rows[value["id"]],value["plan"])["spoken"]):
                    raise ValueError("saved output is not the complete legal executed argmax")
            predictions[task][name] = values
        if name == "frozen_prefix":
            continue
        cfg = json.loads((run/name/"config.json").read_text())
        if (cfg["git_sha"] != execution["git_sha"] or cfg["arm"] != name or cfg["steps"] != 800
                or any(cfg["caps"].values()) or cfg["backbone_updated"] or cfg["dropout"] != 0
                or cfg["feature_manifest_sha256"] != sha(run/"feature_manifest.json")):
            raise ValueError("complete frozen-backbone protocol required")
        frozen = json.loads((run/name/"freeze.json").read_text())
        required_files = {"config.json", "head.pt", "best.json", "reload_parity.json",
                          *[t+"_predictions.jsonl" for t in tasks]}
        if set(frozen["files"]) != required_files:
            raise ValueError("complete learned policy freeze required")
        for filename, digest in frozen["files"].items():
            path = (run/name/filename).resolve()
            if not path.is_relative_to((run/name).resolve()) or sha(path) != digest:
                raise ValueError("frozen learned policy changed")
        expected_config = {"seed": 4, "rank": 4, "labels": 10, "batch_pairs": 16, "lr": 2e-4,
            "eval_every": 100, "weight_decay": .01, "supervised_rows_per_step": 32,
            "consistency_weight": .5 if name == "consistency" else 0., "confirmation_read": False,
            "original_second_slot": "duplicate_original" if name == "original" else "counterfactual",
            "selection": "equal_task_accuracy; includes_frozen_step_zero; earliest_on_tie"}
        if any(cfg[k] != v for k,v in expected_config.items()):
            raise ValueError("unchanged preregistered training protocol required")
        check_history(json.loads((run/name/"training_log.json").read_text()),
            json.loads((run/name/"best.json").read_text()), cfg,
            {t:report(v["validation"], predictions[t]["frozen_prefix"]) for t,v in tasks.items()},
            {t:report(v["validation"], predictions[t][name]) for t,v in tasks.items()})
        reload = json.loads((run/name/"reload_parity.json").read_text())
        if set(reload) != set(tasks) or any(not r["picks_identical"] or
                r["rows"] != 2*len(tasks[t]["validation"]) or
                not 0 <= r["maximum_logit_difference"] <= 1e-6 for t,r in reload.items()):
            raise ValueError("complete selected-head reload parity required")
        configs[name] = cfg
    for field in ("sources", "initial_trainable_sha256", "schedule_sha256", "rank", "lr", "batch_pairs"):
        if any(configs[a][field] != configs[ARMS[0]][field] for a in ARMS):
            raise ValueError("unmatched learned arms")
    cfg = configs[ARMS[0]]
    schedules = {t:schedule(len(v["train"]), cfg["steps"], cfg["batch_pairs"]//2) for t,v in tasks.items()}
    ids = [[tasks[t]["train"][i]["id"] for t in tasks for i in schedules[t][step]] for step in range(cfg["steps"])]
    if cfg["schedule_sha256"] != hashlib.sha256(json.dumps(ids).encode()).hexdigest():
        raise ValueError("training exposure differs from the full task schedules")
    return predictions, configs, {"training_git_sha": execution["git_sha"],
        "source_features_sha256": sha(run/"source_features.jsonl"), "feature_manifest_sha256": sha(run/"feature_manifest.json"),
        "complete": True, "sources_verified": list(sources), "confirmation_read": False,
        "histories": {arm:sha(run/arm/"training_log.json") for arm in ARMS},
        "selection_and_exposure_verified": True, "complete_reload_parity": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--numeric-data-dir",type=Path,required=True)
    p.add_argument("--context-data-dir",type=Path,required=True)
    p.add_argument("--numeric-incumbent",type=Path,required=True)
    p.add_argument("--context-incumbent",type=Path,required=True)
    p.add_argument("--context-program",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.out.exists():
        raise ValueError("new immutable joint report required")
    tasks, sources = load_tasks(a.numeric_data_dir,a.context_data_dir,0,0)
    predictions,configs,checked = audit(a.run,tasks)
    for task in tasks:
        for split in ("train","validation"):
            if configs[ARMS[0]]["sources"][task][split]["sha256"] != sources[task][split]["sha256"]:
                raise ValueError("full task input differs from training")
    result, macros = {}, {}
    for task, values in tasks.items():
        pairs = values["validation"]
        rows = [r for p in pairs for r in (p["original"],p["mutation"])]
        for name, pred in list(predictions[task].items()):
            by_id = {r["id"]:r for r in pred}
            predictions[task][name+"_fixes"] = [prediction(r,source_fixes(r,by_id[r["id"]]["plan"])) for r in rows]
        incumbent_path = a.numeric_incumbent if task == "numeric" else a.context_incumbent
        incumbent = read(incumbent_path)
        report(pairs, incumbent)
        by_id = {r["id"]:r for r in incumbent}
        if any(by_id[r["id"]]["plan"] != incumbent_pick(r,by_id[r["id"]]["tagger_labels"],fixes=True) for r in rows):
            raise ValueError("incumbent choice differs from its preserved source labels")
        predictions[task]["incumbent_fixes"] = incumbent
        contrasts = [("consistency","augmentation"),("consistency_fixes","augmentation_fixes"),
                     ("augmentation","original"),("augmentation_fixes","original_fixes")]
        contrasts += [(arm, control) for arm in ARMS for control in ("frozen_prefix","frozen_prefix_fixes","incumbent_fixes")]
        contrasts += [(arm+"_fixes","frozen_prefix_fixes") for arm in ARMS]
        if task == "context":
            predictions[task]["frozen_json_program"] = read(a.context_program)
            contrasts += [(arm,"frozen_json_program") for arm in ARMS]
            result[task] = order_report(pairs,predictions[task],contrasts)
        else:
            result[task] = {"reports": {name:report(pairs,v) for name,v in predictions[task].items()},
                "contrasts": {x+"_minus_"+y:paired_interval(pairs,predictions[task][x],predictions[task][y]) for x,y in contrasts}}
        for name, pred in predictions[task].items():
            write(a.out/task/(name+".jsonl"),pred)
    common = set(result["numeric"]["reports"]) & set(result["context"]["reports"])
    for name in sorted(common):
        macros[name] = sum(result[t]["reports"][name]["slices"]["all"]["accuracy"] for t in tasks)/len(tasks)
    write_json(a.out/"report.json",{"tasks": result,"macro_accuracy": macros,"audit": checked,
        "selected_steps": {arm:json.loads((a.run/arm/"best.json").read_text())["step"] for arm in ARMS},
        "inputs": {"numeric_incumbent": sha(a.numeric_incumbent),"context_incumbent": sha(a.context_incumbent),
                    "context_json_program": sha(a.context_program),"source_fixes_policy": sha(Path(__file__))},
        "source_fixes": "existing_longest_complete_currency_or_ordinal_group; otherwise_raw_program",
        "limitation": "selected_development_not_independent_confirmation_or_human_pronunciation"})
    print(json.dumps({"macro_accuracy": macros,"scores": {t:{n:r["slices"]["all"]["complete_edit"] for n,r in x["reports"].items()}
                                                         for t,x in result.items()}},indent=2))


if __name__ == "__main__":
    main()
