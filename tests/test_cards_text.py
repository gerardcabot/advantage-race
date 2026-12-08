from __future__ import annotations

import pytest

from advantage_race import cards_text

NUMBERS = {
    "n_h": 11.24,
    "r_split": 0.62,
    "interval": [0.41, 0.77],
    "league": "0.84 s",
    "n_star_up": 37.2,
    "n_star": 18.1,
    "k": 6,
    "diagnostic": "R-hat 1.03",
}


def test_status_two_sentence_matches_the_design_wording() -> None:
    text = cards_text.metric_sentence("Decision time", "separates_players", NUMBERS)
    assert text == (
        "Decision time separates players in these ten games: for a player with 11.2 catches, 62% of the spread between players is "
        "not chance (split-half by possessions; 95% interval [41%, 77%]). Each player's value is pulled toward the league average "
        "(0.84 s) in proportion to how few catches he has."
    )


def test_status_three_sentence_gives_both_catch_counts_rounded_up() -> None:
    text = cards_text.metric_sentence("Decision time", "separates_high_volume_players", NUMBERS)
    assert "needs about 38 catches (about 19 at the point estimate)" in text
    assert "6 players reach that and are shown." in text


def test_status_four_and_one_sentences() -> None:
    four = cards_text.metric_sentence("Shoot share", "does_not_separate_players", NUMBERS)
    assert four.startswith("Shoot share does not separate players in ten games")
    assert "split-half 0.62, 95% interval [0.41, 0.77]" in four
    one = cards_text.metric_sentence("Shoot share", "fit_failed", NUMBERS)
    assert one == "Shoot share: the model did not converge (R-hat 1.03); no player values are shown."


def test_player_lines_follow_the_status() -> None:
    numbers = {"value": "0.71 s", "low": "0.52", "high": "0.90", "reliability": 0.58, "n": 7, "league": "0.84 s", "n_star_up": 37.2}
    assert cards_text.player_line("separates_players", True, numbers) == "0.71 s (95% interval [0.52, 0.90]; own-catch weight 58%)"
    assert cards_text.player_line("separates_players", False, numbers).startswith("7 catches: too few to show")
    assert cards_text.player_line("separates_high_volume_players", False, numbers) == "fewer than 38 catches: not shown"
    assert cards_text.player_line("does_not_separate_players", True, numbers) is None
    assert cards_text.player_line("fit_failed", True, numbers) is None


def test_infinite_catches_needed_is_printed_as_infinity() -> None:
    assert cards_text.catches_needed(float("inf")) == "∞"
    assert cards_text.catches_needed(None) == "∞"
    assert cards_text.catches_needed(10.0) == "10"
    assert cards_text.catches_needed(10.01) == "11"


@pytest.mark.parametrize("word", ["skill", "elite", "rank", "ranked", "percentile", "causes", "better decision-maker"])
def test_forbidden_words_are_caught(word: str) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        cards_text.check_text([f"This player has {word} here."])


def test_fast_and_slow_are_forbidden_only_without_a_shown_player() -> None:
    assert cards_text.forbidden_found("a fast decision", shown_player=True) == []
    assert cards_text.forbidden_found("a fast decision", shown_player=False) == ["fast"]
    assert cards_text.forbidden_found("breakfast", shown_player=False) == []


def test_every_template_sentence_passes_the_word_check() -> None:
    texts = [cards_text.metric_sentence("M", status, NUMBERS) for status in cards_text.STATUS_NUMBER]
    texts += [
        cards_text.between_games_sentence(33, 0.4, [0.1, 0.6]),
        cards_text.p1_status_note("does_not_separate_players"),
        cards_text.scope_line("Player", 2, 40, 31),
        cards_text.D1_STATUS_FOUR,
    ]
    cards_text.check_text(texts, shown_player=False)


def test_convergent_sentence_reports_direction_and_null() -> None:
    null = cards_text.convergent_sentence({"rho": 0.1, "interval": [-0.1, 0.3], "players": 40}, -1)
    assert null.startswith("Decision time in ten games does not line up")
    opposite = cards_text.convergent_sentence({"rho": 0.4, "interval": [0.2, 0.6], "players": 40}, -1)
    assert opposite.endswith("the opposite direction to the expected one.")
    expected = cards_text.convergent_sentence({"rho": -0.4, "interval": [-0.6, -0.2], "players": 40}, -1)
    assert expected.endswith("40 players).")


def test_p1_note_says_it_is_not_a_blind_test() -> None:
    note = cards_text.p1_status_note("separates_players")
    assert "the status found is 2 (separates_players)" in note
    assert "not a blind test" in note


def test_reliable_is_forbidden_for_a_metric_below_the_threshold() -> None:
    assert cards_text.forbidden_found("a reliable measure", separates=True) == []
    assert cards_text.forbidden_found("a reliable measure", separates=False) == ["reliable"]
    assert cards_text.forbidden_found("unreliable", separates=False) == []


def test_convergent_sentence_in_the_opposite_direction_says_smaller_share() -> None:
    text = cards_text.convergent_sentence({"rho": 0.4, "interval": [0.2, 0.6], "players": 40}, -1)
    assert "larger share" not in text
    assert text == (
        "Players who decide faster after the catch in these ten games take a smaller share of their season shots as catch-and-shoot "
        "(Spearman 0.40, 95% interval [0.20, 0.60]; 40 players): the opposite direction to the expected one."
    )


def test_status_two_interval_is_printed_in_percent_like_the_estimate() -> None:
    text = cards_text.metric_sentence("Decision time", "separates_players", NUMBERS)
    assert "62% of the spread between players is not chance (split-half by possessions; 95% interval [41%, 77%])" in text


def test_uncalibrated_player_line_gives_the_calibration_reason() -> None:
    numbers = {"value": "0.71", "low": "0.5", "high": "0.9", "reliability": 0.58, "n": 40, "league": "0.84 s", "n_star_up": 37.2}
    line = cards_text.player_line("separates_players", False, numbers, calibrated=False)
    assert line == "not shown: rule not calibrated for this metric"
