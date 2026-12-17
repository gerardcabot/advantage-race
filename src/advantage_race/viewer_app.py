from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st

from advantage_race.acquisition import HttpTransport, NetworkPolicy, RetryPolicy
from advantage_race.paths import DEFAULT_CACHE_DIR
from advantage_race.viewer_data import (
    GameView,
    Match,
    episode_positions,
    filter_episodes,
    frame_window,
    game_ready,
    load_game_view,
    load_matches,
    prepare_command,
    prepare_environment,
    stage_of,
)
from advantage_race.viewer_figures import Roles, court_figure, gap_figure, hazard_figure
from advantage_race.viewer_results import (
    BUNDLE_NAME,
    ViewerResults,
    fetch_bundle,
    option_values,
    read_bundle,
    read_value_outputs,
    results_source,
)

TIMEOUT_S = 60.0
ATTEMPTS = 3
BACKOFF_S = 5.0
STAGES = {
    "download": "Downloading the tracking and events from SkillCorner's open-data repository (about 40 MB, sha256-verified)",
    "build": "Building smoothed tracks and catch episodes (about 20-60 s)",
    "done": "Ready",
}
MAX_ANIMATION_FRAMES = 300
HORIZONS = {"possession": "the rest of the possession", "chance": "the current chance"}
REPOSITORY = "https://github.com/gerardcabot/advantage-race"
METHOD_LINK = f"Method details: [README]({REPOSITORY}/blob/master/README.md) and [full results]({REPOSITORY}/tree/master/docs)."
ABOUT = f"""
- **Catch**: a frontcourt catch after a completed pass, followed until the receiver's first decision: shoot, pass, drive,
  dribble or other (isolations, post-ups, fouls drawn, turnovers, end of the touch). Catches decided at the moment of the catch
  have no distance to follow and are hidden unless you untick the filter.
- **Advantage**: the distance from the closest defender to the receiver, measured ten times a second from the smoothed
  tracking. In the distance chart, the dotted red line follows the defender assigned to the receiver at the catch (guarding
  model of Franks et al., 2015).
- **Expected closing curve**: how the distance shrinks on average for a catch that starts with the same distance (and, if
  selected, in the same court zone), with its 95% interval. It describes the typical closeout, not this catch.
- **Decision risk**: the probability of each decision in the next 0.1 s while no decision has been made yet. The model was fitted
  on all ten games, this one included.
- **Value of each option**: expected points of passing and of driving. These are averages, not the effect of choosing an option.

{METHOD_LINK}
"""


def setting(name: str) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    try:
        secret = st.secrets.get(name)
    except FileNotFoundError:
        return None
    return str(secret) if secret else None


def cache_dir() -> Path:
    return Path(setting("ADVANTAGE_RACE_CACHE_DIR") or DEFAULT_CACHE_DIR)


def transport() -> HttpTransport:
    return HttpTransport(NetworkPolicy(TIMEOUT_S, RetryPolicy(ATTEMPTS, BACKOFF_S)))


@st.cache_data(show_spinner="Reading the list of games")
def matches(directory: str) -> list[Match]:
    return load_matches(Path(directory), transport())


@st.cache_resource(show_spinner=False)
def model_results(directory: str) -> tuple[ViewerResults | None, str]:
    local = Path(directory) / "viewer" / BUNDLE_NAME
    url = setting("ADVANTAGE_RACE_RESULTS_URL")
    sha256 = setting("ADVANTAGE_RACE_RESULTS_SHA256")
    try:
        if not local.is_file() and url and sha256:
            fetch_bundle(url, sha256, local, transport())
        if local.is_file():
            return read_bundle(local), results_source(url)
    except (OSError, ValueError, RuntimeError) as error:
        return None, f"Model results could not be loaded: {error}"
    return None, "Model results not loaded: showing the tracking data only"


@st.cache_resource(show_spinner="Loading the game's episodes", max_entries=3)
def game_view(directory: str, game_id: int) -> GameView:
    return load_game_view(Path(directory), game_id)


@st.cache_data(show_spinner=False)
def value_outputs(directory: str) -> dict[str, dict[str, object]]:
    return read_value_outputs(Path(directory) / "value" / "outputs")


def prepare(directory: Path, match: Match) -> bool:
    with st.status(f"Preparing {match.label}", expanded=True) as status:
        process = subprocess.Popen(
            prepare_command(directory, match.game_id),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=prepare_environment(os.environ),
        )
        output: list[str] = []
        for line in process.stdout or ():
            stage = stage_of(line)
            if stage is None:
                output.append(line)
            else:
                st.write(STAGES.get(stage, stage))
        if process.wait() != 0:
            status.update(label=f"Could not prepare {match.label}", state="error")
            st.code("".join(output[-40:]) or "no output")
            return False
        status.update(label=f"{match.label} ready", state="complete", expanded=False)
    return True


def episode_header(episode: pd.Series, view: GameView) -> None:
    st.subheader(f"Receiver: {episode['receiver']}")
    columns = st.columns(4)
    columns[0].metric("decision", episode["decision"])
    columns[1].metric("time to decision", f"{episode['duration_s']:.1f} s")
    gap = episode["closest_distance_at_catch"]
    columns[2].metric("closest defender at the catch", "n/a" if pd.isna(gap) else f"{gap:.1f} ft")
    points = episode["possession_points_after_catch"]
    columns[3].metric("points in the rest of the possession", "n/a" if pd.isna(points) else f"{int(points)}")
    st.caption(
        f"{episode['clock']} · {episode['offense']} attacking · pass from {episode['passer']} · zone {episode['zone']} · "
        f"closest defender at the catch {episode['closest_defender']} · assigned defender {episode['assigned_defender']} · "
        f"id {episode['episode_id']}"
    )


def court_panel(episode: pd.Series, view: GameView) -> None:
    start, stop = frame_window(episode, view.frame_rate)
    players, ball = episode_positions(view, start, stop)
    if players.empty:
        st.info("No tracking positions in this window.")
        return
    step = max(1, len(players["frameIdx"].unique()) // MAX_ANIMATION_FRAMES + 1)
    defender = episode["closest_defender_id"]
    roles = Roles(int(episode["offense_team_id"]), int(episode["receiver_id"]), None if pd.isna(defender) else int(defender), view.players)
    st.plotly_chart(court_figure(players, ball, roles, float(episode["catch_frame"]), view.frame_rate, step))
    st.caption(
        "Player positions from the pass to the decision, with one extra second on each side. Blue: attacking team; red: defending team. "
        "The rings mark the receiver and the defender closest at the catch, joined by the dotted line. Press play or drag the slider."
    )


def gap_panel(episode: pd.Series, view: GameView, results: ViewerResults | None) -> pd.DataFrame:
    gaps = view.gaps[view.gaps["episode_id"].eq(episode["episode_id"])]
    if gaps.empty:
        st.info("This catch was decided at the moment of the catch, so there is no distance to follow over time.")
        return gaps
    reference = None
    label = "expected closing"
    if results is not None and results.matches_game(view.game_id, view.episodes_key) and pd.notna(gaps["gap"].iloc[0]):
        zone = episode["zone"] if st.session_state.get("zone_curve", True) else None
        reference = results.closing.curve(
            float(gaps["gap"].iloc[0]), gaps["time_s"].to_numpy(), zone if zone in results.closing.zones else None
        )
        label = f"expected closing ({zone if zone in results.closing.zones else 'typical catch'})"
    st.plotly_chart(gap_figure(gaps, reference, episode["decision"], label))
    if results is not None:
        half = results.metadata["typical_half_life_s"]
        attractor = results.metadata["typical_attractor_ft"]
        st.caption(
            "The dashed line is the expected closing curve: how the distance shrinks on average for a catch that starts with this "
            "same distance, fitted on all ten games. It is not a fit to this catch. "
            f"On a typical catch the distance halves in {half[1]:.2f} s [{half[0]:.2f}, {half[2]:.2f}] and levels off near "
            f"{attractor[1]:.2f} ft [{attractor[0]:.2f}, {attractor[2]:.2f}]. "
            "Error bars: tracking measurement error (±1 sd). Time 0 is the first measurement after the catch."
        )
    return gaps


def race_panel(episode: pd.Series, view: GameView, results: ViewerResults | None, gaps: pd.DataFrame) -> None:
    st.subheader("Decision risk along the catch")
    if results is None:
        st.info("Model results are not loaded, so the decision risks are not shown.")
        return
    if not results.matches_game(view.game_id, view.episodes_key):
        st.warning("The model results were computed on a different version of this game's catches, so they are not shown.")
        return
    hazards = results.hazards.for_episode(str(episode["episode_id"]))
    if hazards.empty or gaps.empty:
        st.info("No decision risks for this catch: it was decided at the catch or its distance at the catch was not measured.")
        return
    st.plotly_chart(hazard_figure(hazards, gaps, results.hazards.causes))
    held_out = (
        "On held-out games, adding the distance and its closing speed improved these predictions, mostly for shots. "
        if results.metadata["race_gate_outcome"] == "pass"
        else ""
    )
    st.caption(
        "The probability that the receiver shoots, passes, drives, dribbles or does something else in the next 0.1 s, given no "
        "decision yet, from the current distance and how fast it closes. Line: mean; band: 95% interval. The model was fitted on "
        "all ten games, this one included, so these are fitted values, not predictions for an unseen game. "
        f"{held_out}"
        "'other' groups isolations, post-ups, fouls drawn, turnovers and the end of the touch."
    )


def value_panel(episode: pd.Series, directory: str, results: ViewerResults | None) -> None:
    outputs = value_outputs(directory) or (results.metadata.get("value_outputs", {}) if results is not None else {})
    if not outputs:
        return
    values = option_values(outputs, int(episode["receiver_id"]))
    if not values:
        return
    st.subheader("Value of each option")
    rows = [
        {
            "option": value.option,
            "points": round(value.estimate, 3),
            "95% interval": "n/a" if value.low is None else f"[{value.low:.3f}, {value.high:.3f}]",
            "points counted over": HORIZONS.get(value.horizon, value.horizon),
            "what it is": value.label,
        }
        for value in values
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Expected points of each option. These are averages, not the effect of choosing that option.")


def main() -> None:
    st.set_page_config(page_title="Advantage race viewer", layout="wide")
    st.title("Advantage race: catches frame by frame")
    st.caption(
        "ACB 2025-26, ten games of SkillCorner open tracking data. Each catch is a frontcourt catch after a completed pass: "
        "how far the closest defender is, how fast that space closes compared with the expected closing curve, and what the "
        "receiver decided. " + METHOD_LINK
    )
    directory = cache_dir()
    try:
        games = matches(str(directory))
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"Could not read the list of games from SkillCorner's repository: {error}")
        return
    results, results_message = model_results(str(directory))
    with st.sidebar:
        st.header("Select")
        match = st.selectbox("Game", games, format_func=lambda item: item.label)
        st.toggle("Expected curve for the catch's court zone", value=True, key="zone_curve")
        st.caption(results_message)
    if match is None:
        return
    if not game_ready(directory, match.game_id) and not prepare(directory, match):
        return
    view = game_view(str(directory), match.game_id)
    table = view.episodes
    with st.sidebar:
        offense = st.selectbox(
            "Attacking team", [None, *sorted(table["offense"].unique())], format_func=lambda item: "all" if item is None else item
        )
        candidates = filter_episodes(table, offense)
        receiver = st.selectbox(
            "Receiver", [None, *sorted(candidates["receiver"].unique())], format_func=lambda item: "all" if item is None else item
        )
        decisions = st.multiselect("Decision", sorted(table["risk"].dropna().unique()))
        at_risk_only = st.checkbox("Only catches with a distance to follow (not decided at the catch)", value=True)
        shown = filter_episodes(table, offense, receiver, decisions, at_risk_only)
        st.caption(f"{len(shown)} of {len(table)} catches")
        if shown.empty:
            st.warning("No catch matches these filters.")
            return
        chosen = st.selectbox("Catch", shown["episode_id"], format_func=lambda item: shown.set_index("episode_id").at[item, "label"])
    episode = shown.set_index("episode_id").loc[chosen].copy()
    episode["episode_id"] = chosen
    episode_header(episode, view)
    left, right = st.columns([1.1, 1])
    with left:
        court_panel(episode, view)
    with right:
        st.subheader("Advantage: distance from the defender to the receiver")
        gaps = gap_panel(episode, view, results)
    race_panel(episode, view, results, gaps)
    value_panel(episode, str(directory), results)
    with st.expander("How to read this viewer"):
        st.markdown(ABOUT)
