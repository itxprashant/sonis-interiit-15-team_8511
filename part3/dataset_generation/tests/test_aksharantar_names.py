"""aksharantar_names: lexicon pick, word-by-word compose, fill (no overwrite, both formats), held-out score, merge precedence. Fake data."""
import json
import zipfile

from dataset_generation.data.final_v7 import aksharantar_names as an

HDR7 = "qid\ten\thi\tta\tsitelinks\tcategory\tcountry"
HDR9 = HDR7 + "\thi_src\tta_src"


def pairs(rows):
    return [(n, r, s, sc) for n, r, s, sc in rows]


def test_lexicon_pick_count_then_score_then_lexicographic(tmp_path):
    table, read, kept = an.build_lexicon(pairs([
        ("अ", "a", "IndicCorp", -0.5), ("आ", "a", "IndicCorp", -0.1), ("आ", "a", "Dakshina", None),     # आ: count 2
        ("अना", "ana", "IndicCorp", -0.9), ("आना", "ana", "IndicCorp", -0.2),                            # tie on count: higher score
        ("आम", "am", "Samanantar", None), ("अम", "am", "Samanantar", None),                              # tie on both: lexicographic
        ("हम", "hum", "Existing", None),                                                               # Hindi Existing dropped
        ("क", "k3", "Dakshina", None),                                                                  # not letters only
    ]), "hi")
    assert read["Existing"] == 1 and kept["Existing"] == 0 and ("hum", "हम") not in table
    an.write_lex(tmp_path / "lex_hi.tsv", an.lex_rows(table))
    lex = an.load_lex(tmp_path, "hi")
    assert lex["a"] == "आ" and lex["ana"] == "आना" and lex["am"] == "अम" and "k3" not in lex
    assert an.load_lex(tmp_path, "hi", min_count=2) == {"a": "आ"}


def test_first_letter_filter_drops_misaligned_pair():
    assert an.row_ok("hi", "कमल", "kamal", "Dakshina") and not an.row_ok("hi", "कमल", "mohan", "Dakshina")
    assert an.row_ok("ta", "இது", "idhu", "IndicCorp") and not an.row_ok("hi", "हम", "hmm", "Existing")


LEX = {"anna": "अन्ना", "bell": "बेल", "smith": "स्मिथ", "of": "ऑफ", "x": "एक्स"}


def test_compose_all_or_nothing_and_hyphens():
    assert an.compose("Anna Bell", LEX) == "अन्ना बेल"
    assert an.compose("Bell-Smith", LEX) == "बेल-स्मिथ"
    assert an.compose("Anna Zorro", LEX) == ""                 # one word unknown: nothing
    assert an.compose("Anna B. Smith", LEX) == ""              # an initial stays unfilled, so the entry does
    assert an.compose("J Smith", LEX) == ""
    assert an.compose("Anna 2", LEX) == ""
    assert an.compose("", LEX) == ""


def write_dir(d, header, rows):
    d.mkdir()
    (d / "person_x.tsv").write_text("\n".join([header] + ["\t".join(r) for r in rows]) + "\n", encoding="utf-8")


def make_lex(d):
    for l in ("hi", "ta"):
        (d / f"lex_{l}.tsv").write_text("latin\tnative\tcount\tscore\tsources\n" + "".join(
            f"{k}\t{v if l == 'hi' else v + 'த'}\t1\t0.0000\tDakshina:1\n" for k, v in LEX.items()), encoding="utf-8")


def test_fill_both_formats_never_overwrites(tmp_path):
    make_lex(tmp_path)
    write_dir(tmp_path / "v1", HDR7, [["Q1", "Anna Bell", "", "", "5", "person", "x"], ["Q2", "Bell", "मौजूद", "", "5", "person", "x"]])
    write_dir(tmp_path / "v2", HDR9, [["Q1", "Anna Bell", "", "", "5", "person", "x", "", ""],
                                      ["Q2", "Bell", "मौजूद", "", "5", "person", "x", "label", ""],
                                      ["Q3", "Anna Zorro", "", "", "5", "person", "x", "", ""]])
    for name in ("v1", "v2"):
        an.cmd_fill(tmp_path / name, tmp_path / (name + "_aks"), tmp_path)
        h, rows = an.read_tsv(tmp_path / (name + "_aks") / "person_x.tsv")
        assert h == HDR9.split("\t")
        r1, r2 = (dict(zip(h, r)) for r in rows[:2])
        assert (r1["hi"], r1["hi_src"], r1["ta"], r1["ta_src"]) == ("अन्ना बेल", "aks", "अन्नाத बेलத", "aks")
        assert r2["hi"] == "मौजूद" and r2["hi_src"] in ("", "label") and r2["ta"] == "बेलத"
    h, rows = an.read_tsv(tmp_path / "v2_aks" / "person_x.tsv")
    assert rows[2][2] == "" and rows[2][7] == ""


def test_heldout_scores_only_labelled_native_entries(tmp_path):
    make_lex(tmp_path)
    write_dir(tmp_path / "g", HDR9, [["Q1", "Anna Bell", "अन्ना बेल", "", "5", "person", "x", "label", ""],
                                     ["Q2", "Bell", "बैल", "", "5", "person", "x", "label", ""],
                                     ["Q3", "Zorro", "ज़ोरो", "", "5", "person", "x", "label", ""],
                                     ["Q4", "Bell", "बेल", "", "5", "person", "x", "wiki", ""],         # not a label
                                     ["Q5", "Bell", "Bell", "", "5", "person", "x", "label", ""]])     # not native script
    res = an.cmd_heldout([tmp_path / "g"], tmp_path, tmp_path)
    assert res["hi"]["n"] == 3 and res["hi"]["composable"] == 2 and abs(res["hi"]["exact"] - 0.5) < 1e-9
    assert abs(res["hi"]["cer"] - 1 / 12) < 1e-9                  # 1 edit over 9 + 3 label characters
    assert res["ta"]["n"] == 0
    assert (tmp_path / "heldout_hi.tsv").read_text(encoding="utf-8").splitlines()[0] == "qid\ten\tlabel\taks"


def test_choose_winner_by_cer_on_shared_entries():
    aks = {("Q1", "अब"): "अब", ("Q2", "कख"): "कग", ("Q9", "ऊ"): "ऊ"}
    gem = {("Q1", "अब"): "अब", ("Q2", "कख"): "कख", ("Q8", "ए"): "ऐ"}
    r = an.choose_winner(aks, gem)
    assert r["n"] == 2 and r["winner"] == "gemma" and r["gemma_cer"] < r["aks_cer"]
    assert an.choose_winner(gem, aks)["winner"] == "aks"


def test_merge_precedence_and_alt_columns(tmp_path):
    rows = [["Q1", "Anna Bell", "", "", "5", "person", "x", "", ""], ["Q2", "Bell", "वही", "", "5", "person", "x", "label", ""],
            ["Q3", "Smith", "", "", "5", "person", "x", "", ""]]
    write_dir(tmp_path / "base", HDR9, rows)
    write_dir(tmp_path / "aks", HDR9, [["Q1", "Anna Bell", "A1", "A1t", "5", "person", "x", "aks", "aks"],
                                       ["Q2", "Bell", "वही", "AKS-OVER", "5", "person", "x", "label", "aks"],
                                       ["Q3", "Smith", "", "", "5", "person", "x", "", ""]])
    write_dir(tmp_path / "gem", HDR9, [["Q1", "Anna Bell", "G1", "G1t", "5", "person", "x", "gemma", "gemma"],
                                       ["Q2", "Bell", "वही", "G2t", "5", "person", "x", "label", "gemma"],
                                       ["Q3", "Smith", "G3", "", "5", "person", "x", "gemma", ""]])
    an.cmd_merge(tmp_path / "base", tmp_path / "out", tmp_path / "aks", tmp_path / "gem", None, None, {"hi": "gemma", "ta": "aks"})
    h, rows = an.read_tsv(tmp_path / "out" / "person_x.tsv")
    assert h[-4:] == ["hi_src", "ta_src", "hi_alt", "ta_alt"]
    r = [dict(zip(h, x)) for x in rows]
    assert (r[0]["hi"], r[0]["hi_src"], r[0]["hi_alt"]) == ("G1", "gemma", "A1")        # gemma wins hi, aks kept as alt
    assert (r[0]["ta"], r[0]["ta_src"], r[0]["ta_alt"]) == ("A1t", "aks", "G1t")        # aks wins ta
    assert (r[1]["hi"], r[1]["hi_src"], r[1]["hi_alt"]) == ("वही", "label", "")         # Wikidata always wins
    assert r[1]["ta"] == "AKS-OVER" and r[1]["ta_alt"] == "G2t"
    assert (r[2]["hi"], r[2]["hi_src"], r[2]["hi_alt"]) == ("G3", "gemma", "")           # only one method has it
    sources = (tmp_path / "out" / "SOURCES.md").read_text(encoding="utf-8")
    assert "Precedence" in sources and "person_x" in sources


def test_merge_without_gemma_is_aks_only_and_reads_7_column_base(tmp_path):
    write_dir(tmp_path / "base", HDR7, [["Q1", "Anna Bell", "", "", "5", "person", "x"], ["Q2", "Bell", "वही", "", "5", "person", "x"]])
    write_dir(tmp_path / "aks", HDR9, [["Q1", "Anna Bell", "A1", "", "5", "person", "x", "aks", ""],
                                       ["Q2", "Bell", "वही", "", "5", "person", "x", "", ""]])
    an.cmd_merge(tmp_path / "base", tmp_path / "out", tmp_path / "aks", None, None, None, {})
    h, rows = an.read_tsv(tmp_path / "out" / "person_x.tsv")
    r = [dict(zip(h, x)) for x in rows]
    assert (r[0]["hi"], r[0]["hi_src"]) == ("A1", "aks") and r[1]["hi"] == "वही" and r[1]["hi_src"] == ""


def test_lexicon_reads_zip(tmp_path):
    with zipfile.ZipFile(tmp_path / "hin.zip", "w") as z:
        z.writestr("hin_train.json", json.dumps({"native word": "कमल", "english word": "Kamal", "source": "Wikidata", "score": None}) + "\n")
        z.writestr("hin_test.json", json.dumps({"native word": "कमल", "english word": "kamal", "source": "Dakshina"}) + "\n")
    got = list(an.iter_pairs(tmp_path / "hin.zip"))
    assert [g[1] for g in got] == ["kamal", "kamal"] or len(got) == 2
