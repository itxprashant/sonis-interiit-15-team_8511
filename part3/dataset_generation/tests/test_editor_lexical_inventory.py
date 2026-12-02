import json

import pytest

from dataset_generation.data.pronunciation_editor.lexical_inventory import (
    FILES,
    audit,
    digest,
    parse,
)


def test_preserves_attested_variants_and_context_ambiguity(tmp_path):
    p = tmp_path/"train.tsv"
    p.write_text("कल\tkal\t2\nकल\tKal\t1\nकल\tkala\t1\nकाल\tkal\t3\n", encoding="utf-8")
    words, romans, sources, stats = parse(p)
    assert words["कल"] == {"kal": 3, "kala": 1}
    assert romans["kal"] == {"कल", "काल"}
    assert sources["कल"] == [1, 2, 3]
    assert stats["attestations"] == 7 and stats["normalization_pair_merges"] == 1
    assert stats["ambiguous_roman_types"] == 1


def test_audit_reports_normalized_overlap_and_never_reads_test(tmp_path):
    data = tmp_path/"data"; files = {}
    for relative in FILES:
        p = data/"raw"/relative; p.parent.mkdir(parents=True, exist_ok=True)
        native = "\u0958" if ".train." in relative else "\u0915\u093c"
        p.write_text(native+"\tqa\t1\n", encoding="utf-8")
        files[relative] = {"sha256": digest(p)}
    stage = {"files": files, "all_checks_pass": True, "version": "dakshina_dataset_v1.0",
        "test_partition_read": False, "corpus_holdout_read": False,
        "source": "https://github.com/google-research-datasets/dakshina"}
    (data/"staging.json").write_text(json.dumps(stage))
    (data/"raw/hi/hi.translit.sampled.test.tsv").symlink_to(tmp_path/"missing_do_not_open")
    result = audit(data, tmp_path/"out")
    assert result["train_dev_overlap"]["hi"]["native_types"] == 1
    assert not result["test_partition_read"] and result["discarded_source_rows"] == 0
    (data/"raw"/FILES[0]).write_text("changed\n")
    with pytest.raises(ValueError, match="checksum"):
        audit(data, tmp_path/"changed")
