"""Command line workflow: generate, models, demo, analyze-human, all."""
import argparse
from pathlib import Path
import json

from .analysis import analyze, create_synthetic_demo
from .stimuli import generate, render_survey


def main(argv=None):
    parser=argparse.ArgumentParser(description="Bayesian dot-agency final project")
    parser.add_argument("command",choices=["generate","models","demo","analyze-human","all"],
                        help="generate stimuli, analyze models, demo synthetic pipeline, real human analysis, or all except real data")
    parser.add_argument("--root",type=Path,default=Path.cwd(),help="repository root (default current directory)")
    parser.add_argument("--human-dir",type=Path,default=None,
                        help="folder holding ACTUAL participant CSV exports (for analyze-human only)")
    args=parser.parse_args(argv)
    root=args.root.resolve()
    if args.command in ("generate","all"):
        manifest=generate(root)
        render_survey(root,manifest)
        print(f"Generated {len(manifest)} GIFs, trajectories, and survey/index.html")
    if args.command in ("models","all"):
        analyze(root,output_dir=root/"outputs"/"models_only")
        print("Created model predictions, sensitivity table, and four figures")
    if args.command in ("demo","all"):
        if not (root/"assets"/"manifest.json").exists():
            raise FileNotFoundError("First run `python -m motion_project.cli generate`")
        dest=create_synthetic_demo(root)
        m=analyze(root,human_dir=dest.parent,allow_simulated=True,
                  output_dir=root/"outputs"/"demo_simulated")
        print("SIMULATED DEMO ONLY (NOT real human data):",json.dumps(m,indent=2))
    if args.command=="analyze-human":
        if args.human_dir is None:
            parser.error("--human-dir is required for analyze-human")
        m=analyze(root,human_dir=args.human_dir,
                  output_dir=root/"outputs"/"real_study")
        print("Real participant analysis:",json.dumps(m,indent=2))


if __name__=="__main__":
    main()
