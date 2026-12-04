import argparse
import json
import sys
from pathlib import Path
from typing import List


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for path in (REPO_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


from paw.symbolic_planning.baseline import (  # noqa: E402
    MissingDependencyError,
    SymbolicPlanningConfig,
    run_symbolic_planning_baseline,
)


def load_task_folders(args: argparse.Namespace) -> List[str]:
    folders: List[str] = []
    if args.task_folders:
        folders.extend(args.task_folders)
    if args.task_folders_file:
        path = Path(args.task_folders_file)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    folders.append(stripped)
    return folders


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the GPT-only lifted PDDL symbolic planning baseline."
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("planning_dataset/boil_water"),
        help="Path to the natural-language planning dataset.",
    )
    parser.add_argument(
        "--task_folders",
        nargs="*",
        default=None,
        help="Task folder names or paths, e.g. IMG_0044 IMG_0021.",
    )
    parser.add_argument(
        "--task_folders_file",
        type=Path,
        default=None,
        help="Optional newline-delimited file containing task folder names or paths.",
    )
    parser.add_argument(
        "--all_task_folders",
        action="store_true",
        help="Evaluate every IMG_* task folder under dataset_dir.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/symbolic_planning/boil_water"),
        help="Directory for generated PDDL, plans, and evaluation artifacts.",
    )
    parser.add_argument("--planner_timeout", type=int, default=60)
    parser.add_argument("--max_instances", type=int, default=None)
    parser.add_argument("--skip_evaluation", action="store_true")
    parser.add_argument("--force_regenerate_domain", action="store_true")
    parser.add_argument("--force_regenerate_instances", action="store_true")
    parser.add_argument(
        "--skip_planning",
        action="store_true",
        help="Generate PDDL artifacts without invoking Unified Planning.",
    )
    parser.add_argument(
        "--domain_gpt_engine",
        type=str,
        default="gpt-5.5",
        help="GPT model used only for generating the shared lifted PDDL domain.",
    )
    parser.add_argument(
        "--gpt_engine",
        type=str,
        default="gpt-5.4-mini",
        help="GPT model used for init/goal/problem generation and plan rendering.",
    )
    parser.add_argument(
        "--domain_reasoning_effort",
        type=str,
        default="xhigh",
        help="Reasoning effort used only for generating the shared lifted PDDL domain.",
    )
    parser.add_argument("--reasoning_effort", type=str, default="medium")
    parser.add_argument("--gpt_max_attempts", type=int, default=4)
    parser.add_argument("--domain_name", type=str, default=None)
    parser.add_argument(
        "--goal_source",
        choices=["state_action_sequence_last_state", "goal_from_action_sequence"],
        default="state_action_sequence_last_state",
        help=(
            "Natural-language goal specification to translate into symbolic goals. "
            "Use state_action_sequence_last_state for the final state in the last "
            "state-action pair, or goal_from_action_sequence for the imperative "
            "goal_from_action_sequence.json instruction."
        ),
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    task_folders = load_task_folders(args)
    if not task_folders and not args.all_task_folders:
        parser.error(
            "Specify --task_folders, --task_folders_file, or --all_task_folders."
        )

    domain_name = args.domain_name or "boil_water_lifted"

    config = SymbolicPlanningConfig(
        dataset_dir=args.dataset_dir,
        task_folders=[] if args.all_task_folders else task_folders,
        output_dir=args.output_dir,
        planner_timeout=args.planner_timeout,
        max_instances=args.max_instances,
        skip_evaluation=args.skip_evaluation,
        force_regenerate_domain=args.force_regenerate_domain,
        force_regenerate_instances=args.force_regenerate_instances,
        skip_planning=args.skip_planning,
        domain_gpt_engine=args.domain_gpt_engine,
        gpt_engine=args.gpt_engine,
        domain_reasoning_effort=args.domain_reasoning_effort,
        reasoning_effort=args.reasoning_effort,
        domain_name=domain_name,
        gpt_max_attempts=args.gpt_max_attempts,
        goal_source=args.goal_source,
    )

    try:
        result = run_symbolic_planning_baseline(config)
    except MissingDependencyError as exc:
        print(f"\nDependency error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result["summary"], indent=4, ensure_ascii=False))
    print(f"\nSaved artifacts to: {config.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
