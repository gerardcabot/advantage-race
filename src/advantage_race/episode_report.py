from __future__ import annotations

import pandas as pd

from advantage_race.episodes import CENSORED, DEFINITIONS, RISKS, GameEpisodes, attribute_free_throws, catch_candidates

QUANTILES = (0.25, 0.5, 0.75)


def _event_frontcourt(catches: pd.DataFrame) -> pd.Series:
    located = catches["location"].map(lambda value: isinstance(value, list))
    return pd.Series(catches["location"].where(located).str[0] < 0, index=catches.index).where(located)


def game_quality(game_id: int, result: GameEpisodes, events: dict[str, pd.DataFrame]) -> dict[str, object]:
    catches, unmatched = catch_candidates(events["touches"], events["passes"])
    episodes = result.episodes
    reasons = result.exclusions["reason"].value_counts()
    event_front = _event_frontcourt(catches).set_axis(catches["id"].to_numpy())
    backcourt_ids = result.exclusions.loc[result.exclusions["reason"] == "backcourt_catch", "id"]
    tracked_front = pd.concat([pd.Series(True, index=episodes["episode_id"]), pd.Series(False, index=backcourt_ids)])
    compared = pd.concat([tracked_front.rename("tracking"), event_front.rename("event")], axis=1, join="inner").dropna()
    offsets = episodes["catch_offset_frames"]
    reattributed = attribute_free_throws(events["free_throws"], events["chances"])["chance_reattributed"]
    row: dict[str, object] = {
        "gameId": game_id,
        "completed_passes": int(events["passes"]["complete"].eq(True).sum()),
        "catches": len(catches),
        "unmatched_completed_passes": len(unmatched),
        "frontcourt_by_event_location": int(event_front.eq(True).sum()),
        "frontcourt_agreement_tracking_vs_event": float((compared["tracking"] == compared["event"].astype(bool)).mean())
        if len(compared)
        else float("nan"),
        "episodes": len(episodes),
        "catch_rolland_radius_share": float(episodes["catch_source"].eq("rolland_radius").mean()),
        "catch_approach_end_share": float(episodes["catch_source"].eq("approach_end").mean()),
        "catch_offset_frames_q25_q50_q75": tuple(float(value) for value in offsets.quantile(list(QUANTILES))),
        "receiver_detected_at_catch": float(episodes["catch_receiver_detected"].mean()),
        "closest_defender_detected_at_catch": float(episodes["closest_detected"].mean()),
        "receiver_detected_panel_share": float(result.panel.drop_duplicates(["episode_id", "knot"])["receiver_detected"].mean()),
        "episodes_with_glitch": int(episodes["post_episode_glitch"].sum()),
        "touch_defender_is_closest_at_catch": float(episodes["post_touch_defender_is_closest"].mean()),
        "assigned_is_closest_at_catch": float(episodes["assigned_is_closest"].mean()),
        "free_throws_reattributed": int(reattributed.sum()),
        **{f"guarding_{name}": value for name, value in result.guarding.items()},
    }
    for reason, count in reasons.items():
        row[f"excluded_{reason}"] = int(count)
    for definition in DEFINITIONS:
        column = f"{definition.prefix}risk"
        decided = episodes[f"{definition.prefix}decided_before_catch"]
        row[f"{definition.name}_decided_before_catch"] = int(decided.sum())
        for risk in (*RISKS, CENSORED):
            row[f"{definition.name}_{risk}"] = int((episodes[column].eq(risk) & ~decided).sum())
    return row


def format_quality(rows: list[dict[str, object]]) -> str:
    table = pd.DataFrame(rows).set_index("gameId").fillna(0)
    numeric = table.select_dtypes("number")
    totals = numeric.sum().rename("total")
    excluded = ("share", "agreement", "detected", "closest", "guarding")
    lines = [
        table.T.to_string(),
        "",
        "totals (counts summed over games):",
        totals[[column for column in numeric.columns if not any(word in column for word in excluded)]].to_string(),
    ]
    return "\n".join(lines)
