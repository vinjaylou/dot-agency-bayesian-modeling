"""Reproducible moving-dot stimuli and GIF export; labels never shown to participants."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import GOALS, Parameters

FRAMES = 45  # 45 positions, 44 observed velocities, 43 modeled transitions
FPS = 12


@dataclass(frozen=True)
class StimulusSpec:
    stimulus_id: str
    source_family: str  # physical, agent, ambiguous; never exposed in survey
    motion: str
    start: tuple[float, float]
    initial_velocity: tuple[float, float]
    seed: int
    goal_index: int = 0
    force: tuple[float, float] = (0.0, 0.0)
    goal_acceleration: float = 0.0015
    noise: float = 0.0017


SPECS = [
    StimulusSpec("S01", "physical", "physical", (.33,.22), (.010,.017), 1201, force=(.00005,.00002)),
    StimulusSpec("S02", "physical", "physical", (.72,.24), (-.013,.012), 1202, force=(-.00003,.00008)),
    StimulusSpec("S03", "physical", "physical", (.24,.51), (.017,-.003), 1203, force=(.00007,-.00005)),
    StimulusSpec("S04", "physical", "physical", (.47,.20), (.002,.019), 1204, force=(-.00010,.00000)),
    StimulusSpec("S05", "agent", "agent", (.70,.23), (.014,.004), 1205, goal_index=0),
    StimulusSpec("S06", "agent", "agent", (.27,.22), (-.013,.006), 1206, goal_index=1),
    StimulusSpec("S07", "agent", "agent", (.48,.25), (.007,.009), 1207, goal_index=0),
    StimulusSpec("S08", "agent", "agent", (.48,.23), (-.008,.010), 1208, goal_index=1),
    StimulusSpec("S09", "ambiguous", "agent", (.26,.27), (.012,.011), 1209, goal_index=1, goal_acceleration=.0009, noise=.003),
    StimulusSpec("S10", "ambiguous", "agent", (.70,.23), (-.008,.013), 1210, goal_index=0, goal_acceleration=.0013, noise=.003),
    StimulusSpec("S11", "ambiguous", "physical", (.22,.23), (.010,.010), 1211, force=(.001,.0008), noise=.0012),
    StimulusSpec("S12", "ambiguous", "physical", (.68,.33), (-.016,.003), 1212, force=(.0007,.0008), noise=.0016),
]


def simulate(spec: StimulusSpec, params: Parameters = Parameters()) -> np.ndarray:
    """Generate positions from a specified dynamics family, with fixed random seed.

    Physics: velocity with drag, static wind force, Gaussian innovations.
    Agent: goal-directed soft force toward latent privately perceived goal.
    All trajectories use identical display conventions; no wall collisions.
    """
    rng = np.random.default_rng(spec.seed)
    x = np.empty((FRAMES, 2), dtype=float)
    x[0] = np.array(spec.start)
    x[1] = x[0] + np.array(spec.initial_velocity)
    belief = GOALS[spec.goal_index] + rng.normal(0.0, params.belief_sd, size=2)
    for i in range(1, FRAMES - 1):
        v_prev = x[i] - x[i-1]
        if spec.motion == "physical":
            acceleration = np.array(spec.force)
        elif spec.motion == "agent":
            diff = belief - x[i]
            acceleration = (spec.goal_acceleration * diff
                            / np.sqrt(np.sum(diff ** 2) + params.goal_softening**2))
        else:
            raise ValueError("unknown motion family")
        next_v = params.drag * v_prev + acceleration + rng.normal(0.0, spec.noise, size=2)
        x[i + 1] = x[i] + next_v
    if (np.min(x) < .035 or np.max(x) > .965):
        raise ValueError(f"Stimulus {spec.stimulus_id} escapes arena; change predefined spec, don't clip")
    return x


def _px(pos: np.ndarray, side: int, pad: int) -> tuple[int, int]:
    return (int(pad + pos[0] * (side - 2*pad)),
            int(pad + (1.0 - pos[1]) * (side - 2*pad)))


def render_gif(x: np.ndarray, filename: Path, side: int = 450) -> None:
    """GIF uses a clean arena; target markers are identical for ALL three classes."""
    pad = 26
    frames = []
    for position in x:
        im = Image.new("RGB", (side, side), (250, 251, 253))
        dr = ImageDraw.Draw(im)
        dr.rectangle((pad-3, pad-3, side-pad+3, side-pad+3),
                     outline=(165, 172, 184), width=3)
        for g in GOALS:
            gx, gy = _px(g, side, pad)
            dr.ellipse((gx-11, gy-11, gx+11, gy+11),
                       fill=(230, 187, 81), outline=(139, 107, 45), width=2)
        cx, cy = _px(position, side, pad)
        dr.ellipse((cx-9, cy-9, cx+9, cy+9),
                   fill=(32, 68, 132), outline=(22, 45, 75), width=1)
        frames.append(im)
    filename.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(filename, save_all=True, append_images=frames[1:],
                   duration=int(1000/FPS), loop=0, optimize=True)


def generate(root: Path, render: bool = True) -> list[dict]:
    root = Path(root)
    stimuli_dir = root / "assets" / "animations"
    data_dir = root / "assets" / "trajectories"
    survey_assets = root / "survey" / "assets"
    stimuli_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    survey_assets.mkdir(parents=True, exist_ok=True)
    manifest = []
    for spec in SPECS:
        x = simulate(spec)
        np.savez_compressed(data_dir / f"{spec.stimulus_id}.npz", positions=x,
                            goals=GOALS)
        if render:
            render_gif(x, stimuli_dir / f"{spec.stimulus_id}.gif")
            shutil.copy2(stimuli_dir / f"{spec.stimulus_id}.gif",
                         survey_assets / f"{spec.stimulus_id}.gif")
        manifest.append({"stimulus_id": spec.stimulus_id,
                         "source_family": spec.source_family,
                         "generation_process": spec.motion,
                         "seed": spec.seed,
                         "n_frames": len(x),
                         "gif_path": f"assets/{spec.stimulus_id}.gif"})
    (root / "assets" / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_trajectories(root: Path) -> dict[str, np.ndarray]:
    path = Path(root) / "assets" / "trajectories"
    return {spec.stimulus_id: np.load(path / f"{spec.stimulus_id}.npz")["positions"]
            for spec in SPECS}


def render_survey(root: Path, manifest: list[dict]) -> None:
    template = (Path(root) / "survey" / "survey_template.html").read_text(encoding="utf-8")
    stripped = [{"stimulus_id": row["stimulus_id"], "gif_path": row["gif_path"]}
                for row in manifest]
    html = template.replace("/* STIMULUS_MANIFEST_INJECTION */[]",
                            json.dumps(stripped, separators=(",", ":")))
    (Path(root) / "survey" / "index.html").write_text(html, encoding="utf-8")
