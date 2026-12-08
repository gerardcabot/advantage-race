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
from advantage_race.viewer_results import BUNDLE_NAME, ViewerResults, fetch_bundle, option_values, read_bundle, read_value_outputs

TIMEOUT_S = 60.0
ATTEMPTS = 3
BACKOFF_S = 5.0
STAGES = {
    "download": "Downloading the tracking and events from SkillCorner's open-data repository (about 40 MB, sha256-verified)",
    "build": "Building smoothed tracks and catch episodes (about 20-60 s)",
    "done": "Ready",
}
MAX_ANIMATION_FRAMES = 300
ABOUT = """
- **Catch episode** (step 3): a frontcourt catch after a completed pass, from the catch to the receiver's first decision
  (shoot, pass, drive, dribble or other: isolations, posts, fouls drawn, turnovers, touch ends). Catches decided at or before the
  catch are outside the risk set of steps 4 and 5.
- **Advantage**: the distance from the closest defender to the receiver at each 10 Hz keyframe, computed causally from the
  smoothed positions (steps 2-3). The dotted line is the defender assigned at the catch (Franks et al. guarding weights).
- **Step 4 curve**: the closing model's expected gap for a catch with the same gap at the catch (and, if selected, the same zone),
  with its 95% posterior interval. It describes the typical closeout, not this catch.
- **Step 5 risks**: model A's probability of each decision in the next 0.1 s, given no decision yet. The model was fitted on
  all 10 games, so these are in-sample values.
- **Step 6 values**, when the step 6 outputs exist: expected points of passing and driving, not causal.
- Method, decisions and every number: `docs/decisions.md`, `docs/closing_results.md`, `docs/race_results.md`.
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
            return read_bundle(local), f"model results: {local}"
    except (OSError, ValueError, RuntimeError) as error:
        return None, f"model results could not be loaded: {error}"
    return None, "model results not configured (see docs/viewer.md): showing the tracking data only"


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
    columns = st.columns(5)
    columns[0].metric("receiver", episode["receiver"])
    columns[1].metric("decision", episode["decision"])
    columns[2].metric("time to decision", f"{episode['duration_s']:.1f} s")
    gap = episode["closest_distance_at_catch"]
    columns[3].metric("closest defender at the catch", "n/a" if pd.isna(gap) else f"{gap:.1f} ft")
    points = episode["possession_points_after_catch"]
    columns[4].metric("possession points after the catch", "n/a" if pd.isna(points) else f"{int(points)}")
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
        "Smoothed positions (step 2) from the pass release to the decision, padded by one second. "
        "The dotted line joins the receiver and the defender who was closest at the catch. Press play or drag the slider."
    )


def gap_panel(episode: pd.Series, view: GameView, results: ViewerResults | None) -> pd.DataFrame:
    gaps = view.gaps[view.gaps["episode_id"].eq(episode["episode_id"])]
    if gaps.empty:
        st.info("The ball was released at or before the catch, so this catch is outside the risk set of steps 4 and 5 (no gap trajectory).")
        return gaps
    reference = None
    label = "step 4 curve"
    if results is not None and results.matches_game(view.game_id, view.episodes_key) and pd.notna(gaps["gap"].iloc[0]):
        zone = episode["zone"] if st.session_state.get("zone_curve", True) else None
        reference = results.closing.curve(
            float(gaps["gap"].iloc[0]), gaps["time_s"].to_numpy(), zone if zone in results.closing.zones else None
        )
        label = f"step 4 curve ({'zone ' + zone if zone in results.closing.zones else 'typical catch'})"
    st.plotly_chart(gap_figure(gaps, reference, episode["decision"], label))
    if results is not None:
        half = results.metadata["typical_half_life_s"]
        attractor = results.metadata["typical_attractor_ft"]
        st.caption(
            f"The dashed curve is the step 4 closing model ({results.metadata['closing_model']}, closest defender) "
            "started at this catch's observed gap: the expected path of a catch with the same gap at the catch, not a fit to this catch. "
            f"For the typical catch the half-life is {half[1]:.2f} s [{half[0]:.2f}, {half[2]:.2f}] and the gap levels off near "
            f"{attractor[1]:.2f} ft [{attractor[0]:.2f}, {attractor[2]:.2f}] (docs/closing_results.md). "
            "Error bars: per-observation measurement sd (D22)."
        )
    return gaps


def race_panel(episode: pd.Series, view: GameView, results: ViewerResults | None, gaps: pd.DataFrame) -> None:
    st.subheader("Risk of each decision along the catch (step 5)")
    if results is None:
        st.info("Model results are not loaded, so the race model's risks are not shown.")
        return
    if not results.matches_game(view.game_id, view.episodes_key):
        st.warning("The model results were computed on a different version of this game's episodes, so they are not shown.")
        return
    hazards = results.hazards.for_episode(str(episode["episode_id"]))
    if hazards.empty or gaps.empty:
        st.info("This catch is not in the race model's data (decided at or before the catch, or no measured gap at the catch).")
        return
    st.plotly_chart(hazard_figure(hazards, gaps, results.hazards.causes))
    st.caption(
        "Model A of step 5 (cause-specific discrete-time competing risks with the current gap and closing speed): "
        "the probability of each decision in the next 0.1 s given no decision yet, posterior mean and 95% interval. "
        "In-sample: the model was fitted on all 10 games, this one "
        f"included. Gate 2 outcome: {results.metadata['race_gate_outcome']} ({results.metadata['race_gate_label']}); "
        "the gain over the model without the race terms comes mostly from shots (docs/race_results.md). 'other' groups isolations, posts, "
        "fouls drawn, turnovers and touch ends."
    )


def value_panel(episode: pd.Series, directory: str, results: ViewerResults | None) -> None:
    outputs = value_outputs(directory) or (results.metadata.get("value_outputs", {}) if results is not None else {})
    if not outputs:
        return
    values = option_values(outputs, int(episode["receiver_id"]))
    if not values:
        return
    st.subheader("Value of the options (step 6)")
    rows = [
        {
            "option": value.option,
            "points": round(value.estimate, 3),
            "interval": "n/a" if value.low is None else f"[{value.low:.3f}, {value.high:.3f}]",
            "horizon": value.horizon,
            "what it is": value.label,
        }
        for value in values
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Expected points of each option from step 6 (not causal). See docs/value_results.md for the assumptions behind each value.")


def main() -> None:
    st.set_page_config(page_title="Advantage race viewer", layout="wide")
    st.title("Advantage race: catches frame by frame")
    st.caption(
        "ACB 2025-26, SkillCorner open tracking data (10 games). Each episode is a frontcourt catch after a completed pass: "
        "how far the closest defender is, how fast the gap closes compared with the step 4 curve, and what the receiver decided."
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
        st.toggle("Step 4 curve with the catch's zone effect", value=True, key="zone_curve")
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
        at_risk_only = st.checkbox("Only catches in the race model (not decided at the catch)", value=True)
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
