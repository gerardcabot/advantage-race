from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from advantage_race.cards_reliability import excludes_zero

FORBIDDEN = (
    "better decision-maker",
    "worse decision-maker",
    "skill",
    "elite",
    "hesitates too much",
    "causes",
    "rank",
    "percentile",
)
FORBIDDEN_UNLESS_SHOWN = ("fast", "slow")
FORBIDDEN_BELOW_THRESHOLD = ("reliable",)
EXPECTED_P1_STATUSES = "3 or 4"
STATUS_NUMBER = {
    "separates_players": 2,
    "separates_high_volume_players": 3,
    "does_not_separate_players": 4,
    "fit_failed": 1,
}
D1_STATUS_FOUR = "Closing speed does not separate defenders in ten games, as the closing-curve model already found (D44)."
CALIBRATION_NOTE = "rule not calibrated for this metric"


def number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "NA"
    value = float(value)
    if math.isnan(value):
        return "NA"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    return f"{value:.{digits}f}"


def percent(value: Any) -> str:
    if value is None or not math.isfinite(float(value)):
        return "NA"
    return f"{100 * float(value):.0f}"


def catches_needed(value: Any) -> str:
    if value is None or not math.isfinite(float(value)):
        return "∞"
    return f"{math.ceil(float(value))}"


def metric_sentence(name: str, status: str, numbers: Mapping[str, Any]) -> str:
    interval = numbers.get("interval", [None, None])
    if status == "separates_players":
        return (
            f"{name} separates players in these ten games: for a player with {number(numbers['n_h'], 1)} catches, "
            f"{percent(numbers['r_split'])}% of the spread between players is not chance (split-half by possessions; 95% interval "
            f"[{percent(interval[0])}%, {percent(interval[1])}%]). Each player's value is pulled toward the league average "
            f"({numbers['league']}) in proportion to how few catches he has."
        )
    if status == "separates_high_volume_players":
        return (
            f"{name} does not separate most players in ten games: for a player with {number(numbers['n_h'], 1)} catches only "
            f"{percent(numbers['r_split'])}% of the spread is not chance. Allowing for the uncertainty in how much players differ, a "
            f"player needs about {catches_needed(numbers['n_star_up'])} catches (about {catches_needed(numbers['n_star'])} at the "
            f"point estimate) for his own catches to count as much as the league average; {numbers['k']} players reach that and "
            "are shown."
        )
    if status == "does_not_separate_players":
        return (
            f"{name} does not separate players in ten games: the differences between players are no larger than chance would make "
            f"them (split-half {number(numbers['r_split'])}, 95% interval [{number(interval[0])}, {number(interval[1])}]). "
            f"The league value is {numbers['league']}."
        )
    return f"{name}: the model did not converge ({numbers.get('diagnostic', 'see diagnostics')}); no player values are shown."


def player_line(status: str, shown: bool, numbers: Mapping[str, Any], calibrated: bool = True) -> str | None:
    if status not in ("separates_players", "separates_high_volume_players"):
        return None
    if not calibrated:
        return f"not shown: {CALIBRATION_NOTE}"
    if shown:
        return (
            f"{numbers['value']} (95% interval [{numbers['low']}, {numbers['high']}]; own-catch weight {percent(numbers['reliability'])}%)"
        )
    if status == "separates_players":
        return (
            f"{numbers['n']} catches: too few to show his own value with confidence; the league average ({numbers['league']}) is "
            f"the better guide (model weight on his own catches {percent(numbers['reliability'])}%)"
        )
    return f"fewer than {catches_needed(numbers['n_star_up'])} catches: not shown"


def between_games_sentence(k: int, estimate: Any, interval: Sequence[Any]) -> str:
    return (
        f"Players seen in two games ({k}): the agreement between their two games is {number(estimate)} (95% interval "
        f"[{number(interval[0])}, {number(interval[1])}]); with {k} players this is imprecise."
    )


def p1_status_note(status: str) -> str:
    return (
        f"An earlier look at the spread of decision times between players (step 7 design) made status {EXPECTED_P1_STATUSES} the "
        f"expected result; the status found is {STATUS_NUMBER.get(status, status)} ({status}). The look was taken before the fit, so "
        "this is not a blind test."
    )


def scope_line(name: str, games: int, catches: int, possessions: int) -> str:
    return (
        f"Ten-game numbers describe {name} in the {games} game(s) observed ({catches} catches, {possessions} possessions), with those "
        "team-mates and against those opponents. They are not season ratings. Season numbers come from ACB 2025-26 outside these ten games."
    )


def convergent_sentence(result: Mapping[str, Any], expected_sign: int) -> str:
    rho, interval, k = result["rho"], result["interval"], result["players"]
    if not excludes_zero(interval):
        return (
            f"Decision time in ten games does not line up with the season catch-and-shoot share (Spearman {number(rho)}, interval "
            f"[{number(interval[0])}, {number(interval[1])}])."
        )
    numbers = f"(Spearman {number(rho)}, 95% interval [{number(interval[0])}, {number(interval[1])}]; {k} players)"
    if (rho > 0) == (expected_sign > 0):
        return (
            "Players who decide faster after the catch in these ten games also take a larger share of their season shots as "
            f"catch-and-shoot {numbers}."
        )
    return (
        "Players who decide faster after the catch in these ten games take a smaller share of their season shots as "
        f"catch-and-shoot {numbers}: the opposite direction to the expected one."
    )


def forbidden_found(text: str, shown_player: bool = True, separates: bool = True) -> list[str]:
    lowered = text.lower()
    found = [word for word in FORBIDDEN if re.search(rf"\b{re.escape(word)}", lowered)]
    if not shown_player:
        found.extend(word for word in FORBIDDEN_UNLESS_SHOWN if re.search(rf"\b{word}\b", lowered))
    if not separates:
        found.extend(word for word in FORBIDDEN_BELOW_THRESHOLD if re.search(rf"\b{word}\b", lowered))
    return found


def check_text(texts: Sequence[str], shown_player: bool = True, separates: bool = True) -> None:
    for text in texts:
        found = forbidden_found(text, shown_player, separates)
        if found:
            raise ValueError(f"forbidden words {found} in: {text}")


def table_row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def markdown(cards: Mapping[str, Any], season: Mapping[str, Any], team: Mapping[str, Any], footer: Mapping[str, Any]) -> str:
    lines = ["# Player and team cards (step 8)", ""]
    if cards.get("synthetic"):
        lines += [f"**{cards['synthetic_mark']}**", ""]
    lines += [
        "Generated by `advantage-race cards`. Ten-game numbers describe each player in the games observed; they are not season ratings. "
        "No rank or percentile is printed; a player's own value is shown only where the pre-registered rule (design §7) allows it.",
        "",
        "## Ten-game metrics",
        "",
        table_row(
            ["Metric", "Status", "Split-half (95%)", "Harmonic n", "n* / n*_up", "Model R (harmonic, median)", "Franks D", "Calibration"]
        ),
        table_row(["---"] * 8),
    ]
    for metric in cards["metrics"]:
        reliability = metric["reliability"]
        split = reliability["split_half"]
        model = reliability["model"]
        calibration = metric.get("calibration") or {}
        lines.append(
            table_row(
                [
                    f"{metric['id']} {metric['name']}",
                    metric["status"],
                    f"{number(split['estimate'])} [{number(split['interval'][0])}, {number(split['interval'][1])}]",
                    number(split["harmonic_n"], 1),
                    f"{catches_needed(metric['n_star'])} / {catches_needed(metric['n_star_up'])}",
                    f"{number(model.get('harmonic'))}, {number(model.get('median'))}",
                    number(reliability["franks"]),
                    "calibrated" if calibration.get("calibrated") is True else CALIBRATION_NOTE,
                ]
            )
        )
    lines += ["", "### Sentences", ""]
    for metric in cards["metrics"]:
        lines.append(f"- **{metric['id']}**: {metric['sentence']}")
        for extra in metric.get("notes", []):
            lines.append(f"  - {extra}")
    lines += ["", "### Held-out validation (Brown's TSE on possession halves)", ""]
    lines.append(table_row(["Metric", "TSE EB/naive (95%)", "TSE mean/naive", "SSPE EB/naive (raw)", "Reading"]))
    lines.append(table_row(["---"] * 5))
    for metric in cards["metrics"]:
        validation = metric["validation"]
        estimate, intervals = validation["estimate"], validation["intervals"]
        lines.append(
            table_row(
                [
                    metric["id"],
                    f"{number(estimate['tse_eb_over_naive'])} [{number(intervals['tse_eb_over_naive'][0])}, "
                    f"{number(intervals['tse_eb_over_naive'][1])}]",
                    number(estimate["tse_mean_over_naive"]),
                    number(estimate["sspe_eb_over_naive"]),
                    validation["sentence"],
                ]
            )
        )
    lines += ["", "### Players shown in full", ""]
    for metric in cards["metrics"]:
        chosen = [player for player in metric["players"] if player["shown"]]
        if not chosen:
            continue
        lines.append(f"**{metric['id']} {metric['name']}**")
        lines.append("")
        lines.append(table_row(["Player", "Team", "Catches", "Value (95%)", "Own-catch weight"]))
        lines.append(table_row(["---"] * 5))
        for player in sorted(chosen, key=lambda item: str(item["name"])):
            lines.append(
                table_row(
                    [
                        player["name"],
                        player["team"],
                        player["catches"],
                        f"{number(player['mean'])} [{number(player['low'])}, {number(player['high'])}]",
                        f"{percent(player['reliability'])}%",
                    ]
                )
            )
        lines.append("")
    lines += ["## Season metrics", "", table_row(["Metric", "Status", "Model R at harmonic n", "tau^2_low source"]), table_row(["---"] * 4)]
    for metric in season.get("metrics", []):
        lines.append(
            table_row(
                [
                    f"{metric['id']} {metric['name']}",
                    metric["status"],
                    number(metric["reliability"]["model_at_harmonic"]),
                    metric["tau2_low_label"],
                ]
            )
        )
    for name, value in season.get("not_available", {}).items():
        lines.append(table_row([name, "not available", "NA", value]))
    validity = season.get("convergent_validity", {})
    if validity:
        lines += ["", "### Convergent validity against the season (S5)", ""]
        for key, item in validity.items():
            if isinstance(item, Mapping) and "sentence" in item:
                lines.append(f"- {key}: {item['sentence']}")
    lines += ["", "## Team summary (descriptive)", ""]
    lines.append(table_row(["Team", "Game", "Opponent", "Catches", "P1 mean (95%)", "P2 mean (95%)", "D1 allowed (95%)"]))
    lines.append(table_row(["---"] * 7))
    for row in team.get("team_games", []):
        cells = [row["team_name"], row["game"], row.get("opponent_name") or row.get("opponent"), row["catches"]]
        for metric in ("P1", "P2", "D1"):
            item = row["metrics"].get(metric)
            cells.append("NA" if item is None else f"{number(item['mean'])} [{number(item['interval'][0])}, {number(item['interval'][1])}]")
        lines.append(table_row(cells))
    lines += ["", f"Each team-game interval: {team.get('team_games', [{}])[0].get('label', '') if team.get('team_games') else ''}.", ""]
    if footer.get("sentence"):
        lines += ["## League footer (step 7)", "", footer["sentence"], ""]
    return "\n".join(lines) + "\n"
