"""Test collection. Frozen experiments whose tests import code removed on tagger-interim (2026-11-29: the regex pipeline,
frontend/handoff) are not collected; their code and tests run on branch `docs/audit` @ `b88b2bc` (docs/archive/README.md)."""
collect_ignore = [
    "GEMINI_FULL_PIPELINE",
    "eval/experiments/pronunciation_editor/test_tamil_calendar_handoff.py",
    "eval/experiments/pronunciation_editor/test_tamil_context_phone_aliases.py",
    "eval/experiments/pronunciation_editor/test_tamil_decimal_speech.py",
    "eval/experiments/pronunciation_editor/test_tamil_money_boundary.py",
    "eval/experiments/pronunciation_editor/test_tamil_reader_report.py",
    "eval/experiments/prosody_goal/test_a1_report.py",
    "eval/experiments/prosody_goal/test_a4.py",
    "eval/experiments/prosody_goal/test_bench_build.py",
    "eval/experiments/prosody_goal/test_bench_native.py",
    "eval/experiments/prosody_goal/test_bench_ops.py",
    "eval/experiments/prosody_goal/test_card.py",
    "eval/experiments/prosody_goal/test_cases_goal.py",
    "eval/experiments/prosody_goal/test_design_goal.py",
    "eval/experiments/prosody_goal/test_l1.py",
    "eval/experiments/prosody_goal/test_n.py",
    "eval/experiments/prosody_goal/test_p6.py",
    "eval/experiments/prosody_goal/test_p_align.py",
    "eval/experiments/prosody_goal/test_refreeze.py",
    "eval/experiments/prosody_goal/test_s5.py",
    "eval/experiments/prosody_goal/test_selfcontained.py",
    "eval/experiments/prosody_research/code_test.py",
    "eval/experiments/prosody_research/test_acoustics.py",
    "eval/experiments/prosody_research/test_carry.py",
    "eval/experiments/prosody_research/test_cases.py",
    "eval/experiments/prosody_research/test_design.py",
    "eval/experiments/prosody_research/test_infill.py",
    "eval/experiments/prosody_research/test_measure.py",
    "eval/experiments/prosody_research/test_natural.py",
    "eval/experiments/prosody_research/test_pack.py",
    "eval/experiments/prosody_research/test_pitch.py",
    "eval/experiments/ps_optional/test_edit.py",
    "frontend/experiments/pronunciation_editor/test_tamil_reader_union.py",
    "frontend/experiments/pronunciation_editor/test_tamil_source_item_trace.py",
]

# single tests in otherwise-working frozen experiments that import removed code inside the test
SKIP = {
    "frontend/experiments/source_reader/tests/test_source_reader.py::test_route_flag",
    "eval/experiments/prosody_goal/test_bench_score.py::test_card_metric_values_on_clip",
    "eval/experiments/prosody_goal/test_e4.py::test_morph_ops_wrap_member_d_if_present",
    "eval/experiments/prosody_goal/test_p_model.py::test_prior_and_logistic",
    "eval/experiments/prosody_goal/test_p_model.py::test_the_pause_label_needs_both_aligners_but_the_bin_label_does_not_depend_on_it",
    "eval/experiments/prosody_goal/test_p_model.py::test_training_falls_back_to_the_train_loss_without_labelled_dev_rows",
    "eval/experiments/prosody_goal/test_p_model.py::test_finetune_matches_set_qualified_ids_only",
    "eval/experiments/prosody_goal/test_p_model.py::test_model_learns_the_hidden_switch_rule_and_evaluate_runs",
    "eval/experiments/prosody_research/test_confirm.py::test_the_prompt_pilot_asks_three_things_of_a_slow_voice_and_no_harm_of_a_control",
    "eval/experiments/prosody_research/test_confirm.py::test_the_prompt_pilot_carries_a_candidate_only_when_every_voice_agrees",
    "eval/experiments/prosody_research/test_confirm.py::test_speaker_similarity_is_compared_reply_by_reply_against_the_base_arm",
    "eval/experiments/prosody_research/test_transcript.py::test_a_code_the_reader_wrote_as_two_groups_is_found_as_one",
    "eval/experiments/prosody_research/test_transcript.py::test_the_code_sheet_draws_a_fixed_sample_and_reads_what_a_person_typed",
    "eval/experiments/ps_optional/test_correct.py::test_through_the_real_renderer",
}


def pytest_collection_modifyitems(config, items):
    import pytest
    for it in items:
        if it.nodeid in SKIP:
            it.add_marker(pytest.mark.skip(reason="uses code removed on tagger-interim; run it on docs/audit @ b88b2bc"))
