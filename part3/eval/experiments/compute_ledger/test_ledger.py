import pytest

from eval.experiments.compute_ledger import ledger as L

JOBSTATUS = """Job Id: 1001.server01
    Job_Name = p3_holy
    Job_Owner = someone@login
    resources_used.walltime = 05:30:00
    job_state = F
    queue = standard
    Resource_List.ngpus = 1
    Resource_List.select = 1:ncpus=16:ngpus=1:mem=128G

Job Id: 1002.server01
    Job_Name = fv7_train
    resources_used.walltime = 26:15:00
    job_state = F
    queue = standard
    Resource_List.select = 2:ncpus=16:ngpus=2:mem=96G+1:ncpus=4
    comment = Job run at Mon Nov 24 on (a:ncpus=16:ngpus=2)+(b:ncpus=16:ngpus=2)
	+(c:ncpus=4)

Job Id: 1003.server01
    Job_Name = smoke
    resources_used.walltime = 00:12:00
    job_state = F
    queue = debug
    Resource_List.ngpus = 1

Job Id: 1004.server01
    Job_Name = hash
    resources_used.walltime = 00:10:00
    job_state = F
    queue = debug
    Resource_List.ncpus = 8
"""


def test_parse_jobstatus():
    jobs = {j["job_id"]: j for j in L.parse_jobstatus(JOBSTATUS)}
    assert list(jobs) == ["1001.server01", "1002.server01", "1003.server01", "1004.server01"]
    a, b = jobs["1001.server01"], jobs["1002.server01"]
    assert (a["name"], a["queue"], a["ngpus"], a["walltime_used"], a["state"]) == ("p3_holy", "standard", 1, "05:30:00", "F")
    assert a["gpu_hours"] == 5.5
    assert b["ngpus"] == 4 and b["gpu_hours"] == pytest.approx(4 * 26.25)             # select: 2 chunks x 2 gpus; wrapped comment line ignored
    assert jobs["1004.server01"]["ngpus"] == 0 and jobs["1004.server01"]["gpu_hours"] == 0


def test_hours():
    assert L.hours("01:30:00") == 1.5 and L.hours("100:00:00") == 100 and L.hours("") == 0.0


def test_jobs_csv_keeps_forgotten_rows(tmp_path):
    p = tmp_path / "jobs.csv"
    L.update_jobs(p, L.parse_jobstatus(JOBSTATUS))
    L.update_jobs(p, [{"job_id": "1001.server01", "name": "p3_holy", "queue": "standard", "ngpus": 1, "walltime_used": "06:00:00", "gpu_hours": 6.0, "state": "F"}])
    rows = {r["job_id"]: r for r in L.read_csv(p)}
    assert len(rows) == 4 and float(rows["1001.server01"]["gpu_hours"]) == 6.0            # new row wins, old ones stay
    assert list(L.read_csv(p)[0]) == L.JOB_FIELDS


def test_sum_by_phase(tmp_path):
    jobs = L.parse_jobstatus(JOBSTATUS)
    phases = [{"job_id": "1001", "phase": "bench", "note": "", "estimate": "0"},
              {"job_id": "1002.server01", "phase": "train", "note": "B_s4", "estimate": "0"},
              {"job_id": "1003", "phase": "bench", "note": "smoke", "estimate": "0"},
              {"job_id": "900", "phase": "data", "note": "old job, forgotten", "estimate": "1", "gpu_hours": "40"}]
    rows = {r["phase"]: r for r in L.sum_by_phase(jobs, phases)}
    assert rows["bench"]["gpu_h"] == pytest.approx(5.5 + 0.2) and rows["bench"]["debug_h"] == pytest.approx(0.2)
    assert rows["train"]["gpu_h"] == pytest.approx(105.0)
    assert rows["data"]["gpu_h"] == 40 and rows["data"]["estimated_h"] == 40
    assert rows["(unassigned)"]["jobs"] == 1                                             # 1004 has no phase
    assert "total" in L.render(list(rows.values()))


def test_missing_hours_is_an_error():
    with pytest.raises(ValueError):
        L.sum_by_phase([], [{"job_id": "9", "phase": "x", "note": "", "estimate": "1"}])


def test_cli(tmp_path, capsys):
    raw = tmp_path / "q.txt"; raw.write_text(JOBSTATUS)
    out = tmp_path / "jobs.csv"
    assert L.main(["jobs", str(raw), "--csv", str(out)]) == 0
    (tmp_path / "phases.csv").write_text("job_id,phase,note,estimate\n1001,bench,,0\n")
    assert L.main(["sum", "--jobs", str(out), "--phases", str(tmp_path / "phases.csv")]) == 0
    assert "bench" in capsys.readouterr().out
