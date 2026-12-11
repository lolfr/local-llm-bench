from llmbench.scoring import extract_args, field_ok, norm, score


def test_norm_folds_case_accents_punctuation():
    assert norm("Rosalía!") == "rosalia"
    assert norm("  Björk ") == "bjork"
    assert norm("L'été  indien") == "l ete indien"
    assert norm(None) is None


def test_text_fields_accept_a_list_of_variants():
    assert field_ok("query", ["bohemian rapsody", "bohemian rhapsody"], "Bohemian Rhapsody")
    assert field_ok("artist", ["debussy", "claude debussy"], "Claude Debussy")
    assert not field_ok("query", ["jolene"], "du Jolene")


def test_null_expectation_means_absent_or_empty():
    assert field_ok("artist", None, None)
    assert field_ok("artist", None, "")
    assert field_ok("zones", None, [])
    assert not field_ok("zones", None, ["salon"])
    # volume_level 0 is a real value, not "empty"
    assert not field_ok("volume_level", None, 0)


def test_zones_compared_as_a_set():
    assert field_ok("zones", ["salon", "cuisine"], ["cuisine", "salon"])
    assert not field_ok("zones", ["salon"], "salon")


def test_score_only_evaluates_fields_present_in_expect():
    case = {"expect": {"action": "pause"}}
    fields, ok = score(case, {"action": "pause", "kind": "song", "query": "whatever"})
    assert fields == {"action": True} and ok


def test_no_tool_call_is_only_right_for_out_of_scope():
    assert score({"expect": {"action": "none"}}, None) == ({"action": True}, True)
    assert score({"expect": {"action": "play", "kind": "song"}}, None) == ({"action": False}, False)


def test_extract_args_modes():
    native = {"tool_calls": [{"function": {"arguments": '{"action": "next"}'}}]}
    assert extract_args(native) == ({"action": "next"}, "tool_call")
    as_text = {"content": 'Sure: {"name": "music_intent", "arguments": {"action": "stop"}}'}
    assert extract_args(as_text) == ({"action": "stop"}, "text_json")
    assert extract_args({"tool_calls": [{"function": {"arguments": "{oops"}}]}) == (None, "invalid_json")
    assert extract_args({"content": "Il est midi."}) == (None, "none")
