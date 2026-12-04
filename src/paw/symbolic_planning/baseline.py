import importlib
import json
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from tqdm import tqdm

from .lifted_translators import (
    DOMAIN_GPT_ENGINE,
    LIFTED_DOMAIN_NAME,
    generate_lifted_problem_pddl_with_gpt,
    translate_symbolic_plan_to_natural_with_gpt,
    save_lifted_domain_artifacts,
    translate_lifted_domain_to_pddl,
    translate_lifted_goal_state,
    translate_lifted_initial_state,
    validate_lifted_domain_artifact,
    validate_goal_reachability,
    validate_problem_objects,
    validate_problem_pddl_parse,
)
from .llm_translators import DEFAULT_GPT_ENGINE, DEFAULT_REASONING_EFFORT
from .pddl_utils import (
    extract_ground_truth_action_sequence,
    extract_plan_action_names,
    extract_plan_action_records,
    numeric_summary,
    read_json,
    safe_problem_name,
    write_json,
    write_results_jsonl,
    write_text,
)


SOLVED_STATUSES = {"SOLVED_SATISFICING", "SOLVED_OPTIMALLY"}
GOAL_SOURCE_STATE_ACTION_LAST_STATE = "state_action_sequence_last_state"
GOAL_SOURCE_GOAL_FROM_ACTION_SEQUENCE = "goal_from_action_sequence"
SUPPORTED_GOAL_SOURCES = {
    GOAL_SOURCE_STATE_ACTION_LAST_STATE,
    GOAL_SOURCE_GOAL_FROM_ACTION_SEQUENCE,
}


@dataclass
class SymbolicPlanningConfig:
    dataset_dir: Path
    task_folders: Sequence[str]
    output_dir: Path
    planner_timeout: int = 60
    max_instances: Optional[int] = None
    skip_evaluation: bool = False
    force_regenerate_domain: bool = False
    force_regenerate_instances: bool = False
    skip_planning: bool = False
    domain_gpt_engine: str = DOMAIN_GPT_ENGINE
    gpt_engine: str = DEFAULT_GPT_ENGINE
    domain_reasoning_effort: str = "xhigh"
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    domain_name: str = LIFTED_DOMAIN_NAME
    gpt_max_attempts: int = 4
    goal_source: str = GOAL_SOURCE_STATE_ACTION_LAST_STATE
    results_filename: str = "results.jsonl"
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dataset_dir = Path(self.dataset_dir)
        self.output_dir = Path(self.output_dir)
        if self.goal_source not in SUPPORTED_GOAL_SOURCES:
            raise ValueError(
                f"Unsupported goal_source {self.goal_source!r}; "
                f"expected one of {sorted(SUPPORTED_GOAL_SOURCES)}"
            )


class MissingDependencyError(RuntimeError):
    pass


def natural_sort_key(text: str) -> List[Any]:
    return [int(part) if part.isdigit() else part for part in str(text).split("_")]


def check_unified_planning_available() -> None:
    failures: List[str] = []
    for module_name in ("unified_planning", "unified_planning.io", "unified_planning.shortcuts"):
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            failures.append(f"{module_name}: {type(exc).__name__}: {exc}")
    if failures:
        raise MissingDependencyError(
            "Unified Planning / Fast Downward is not usable in this Python environment. "
            "Install or refresh project requirements first, for example: "
            "python -m pip install -U 'unified-planning[engines]' typing_extensions. "
            f"Import failures: {failures}"
        )


def discover_task_instances(
    dataset_dir: Path,
    task_folders: Sequence[str],
    max_instances: Optional[int] = None,
    goal_source: str = GOAL_SOURCE_STATE_ACTION_LAST_STATE,
) -> List[Tuple[str, str, Path]]:
    dataset_dir = Path(dataset_dir)
    if not task_folders:
        task_folder_paths = sorted(dataset_dir.glob("IMG_*"), key=lambda p: natural_sort_key(p.name))
    else:
        task_folder_paths = []
        for folder in task_folders:
            candidate = Path(folder)
            if not candidate.is_absolute():
                candidate = dataset_dir / folder
            if not candidate.exists():
                raise FileNotFoundError(f"Task folder does not exist: {candidate}")
            task_folder_paths.append(candidate)

    instances: List[Tuple[str, str, Path]] = []
    required = {
        "belief_state.json",
        "state_action_sequence.json",
    }
    if goal_source == GOAL_SOURCE_GOAL_FROM_ACTION_SEQUENCE:
        required.add("goal_from_action_sequence.json")
    for task_folder_path in task_folder_paths:
        for instance_dir in sorted(task_folder_path.glob("plan_step_*"), key=lambda p: natural_sort_key(p.name)):
            if not instance_dir.is_dir():
                continue
            missing = [name for name in required if not (instance_dir / name).exists()]
            if missing:
                print(f"[symbolic_planning] Skipping {instance_dir}; missing {missing}")
                continue
            instances.append((task_folder_path.name, instance_dir.name, instance_dir))
            if max_instances is not None and len(instances) >= max_instances:
                return instances
    return instances


def extract_goal_state_from_state_action_sequence(instance_dir: Path) -> List[str]:
    sequence = read_json(Path(instance_dir) / "state_action_sequence.json")
    if not isinstance(sequence, list) or not sequence:
        raise ValueError(f"state_action_sequence.json is empty or invalid for {instance_dir}")
    last_item = sequence[-1]
    if not isinstance(last_item, Mapping) or "state" not in last_item:
        raise ValueError(f"Last state-action pair does not contain a state for {instance_dir}")
    state = last_item["state"]
    if not isinstance(state, list):
        raise ValueError(f"Last state-action pair state must be a list for {instance_dir}")
    return [str(item).strip() for item in state if str(item).strip()]


def format_goal_state_for_display(goal_state: Sequence[str]) -> str:
    return "; ".join(str(item).strip() for item in goal_state if str(item).strip())


def extract_goal_from_action_sequence(instance_dir: Path) -> str:
    goal_data = read_json(Path(instance_dir) / "goal_from_action_sequence.json")
    if isinstance(goal_data, str):
        goal = goal_data
    elif isinstance(goal_data, Mapping):
        goal = (
            goal_data.get("language_goal")
            or goal_data.get("goal")
            or goal_data.get("natural_language_goal")
            or goal_data.get("task_goal")
        )
    elif isinstance(goal_data, list):
        goal = " ".join(str(item).strip() for item in goal_data if str(item).strip())
    else:
        goal = None
    if not goal or not str(goal).strip():
        raise ValueError(f"Could not extract natural-language goal from {instance_dir}")
    return str(goal).strip()


def load_goal_specification(instance_dir: Path, goal_source: str) -> Dict[str, Any]:
    if goal_source == GOAL_SOURCE_STATE_ACTION_LAST_STATE:
        natural_goal_state = extract_goal_state_from_state_action_sequence(instance_dir)
        return {
            "goal_source": goal_source,
            "goal_input": natural_goal_state,
            "language_goal": format_goal_state_for_display(natural_goal_state),
            "natural_goal_state": natural_goal_state,
            "natural_language_goal": "",
        }
    if goal_source == GOAL_SOURCE_GOAL_FROM_ACTION_SEQUENCE:
        natural_language_goal = extract_goal_from_action_sequence(instance_dir)
        return {
            "goal_source": goal_source,
            "goal_input": natural_language_goal,
            "language_goal": natural_language_goal,
            "natural_goal_state": [],
            "natural_language_goal": natural_language_goal,
        }
    raise ValueError(f"Unsupported goal_source {goal_source!r}")


def load_natural_language_actions(dataset_dir: Path) -> List[Mapping[str, Any]]:
    natural_language_actions = read_json(Path(dataset_dir) / "natural_language_actions.json")
    if not isinstance(natural_language_actions, list):
        raise ValueError("natural_language_actions.json must contain a list")
    return natural_language_actions


def load_or_create_domain_artifacts(config: SymbolicPlanningConfig) -> Dict[str, Any]:
    domain_output_dir = config.output_dir / "domain"
    domain_translation_path = domain_output_dir / "lifted_domain_translation.json"
    natural_language_actions = load_natural_language_actions(config.dataset_dir)

    if domain_translation_path.exists() and not config.force_regenerate_domain:
        artifact = validate_lifted_domain_artifact(read_json(domain_translation_path))
        artifact.setdefault("natural_language_actions", natural_language_actions)
        write_text(domain_output_dir / "domain.pddl", artifact["domain_pddl"])
        return artifact

    artifact = translate_lifted_domain_to_pddl(
        natural_language_actions,
        engine=config.domain_gpt_engine,
        reasoning_effort=config.domain_reasoning_effort,
        domain_name=config.domain_name,
        max_attempts=config.gpt_max_attempts,
    )
    save_lifted_domain_artifacts(domain_output_dir, artifact)
    return artifact


def load_existing_instance_artifacts(
    instance_output_dir: Path,
    domain_artifact: Mapping[str, Any],
    goal_source: str,
) -> Optional[Dict[str, Any]]:
    symbolic_path = instance_output_dir / "symbolic_init_goal.json"
    problem_path = instance_output_dir / "problem.pddl"
    if not symbolic_path.exists() or not problem_path.exists():
        return None
    data = read_json(symbolic_path)
    data["problem_pddl"] = problem_path.read_text(encoding="utf-8")
    try:
        if data.get("goal_source") != goal_source:
            raise ValueError(
                f"cached artifact used goal_source={data.get('goal_source')!r}, "
                f"expected {goal_source!r}"
            )
        if goal_source == GOAL_SOURCE_STATE_ACTION_LAST_STATE and not data.get("natural_goal_state"):
            raise ValueError("cached artifact is missing natural_goal_state")
        if goal_source == GOAL_SOURCE_GOAL_FROM_ACTION_SEQUENCE and not (
            data.get("natural_language_goal") or data.get("language_goal")
        ):
            raise ValueError("cached artifact is missing natural_language_goal")
        validate_problem_objects(data.get("problem_objects", []), domain_artifact)
        validate_goal_reachability(
            domain_artifact=domain_artifact,
            init_positive=data.get("init_positive", []),
            goal_positive=data.get("goal_positive", []),
            goal_negative=data.get("goal_negative", []),
        )
        validate_problem_pddl_parse(domain_artifact, data["problem_pddl"])
    except Exception as exc:
        print(
            f"[symbolic_planning] Regenerating {instance_output_dir}; "
            f"existing problem artifact is invalid: {type(exc).__name__}: {exc}"
        )
        return None
    return data


def generate_instance_problem(
    *,
    config: SymbolicPlanningConfig,
    domain_artifact: Mapping[str, Any],
    task_folder: str,
    plan_folder: str,
    instance_dir: Path,
    instance_output_dir: Path,
) -> Dict[str, Any]:
    if not config.force_regenerate_instances:
        existing = load_existing_instance_artifacts(
            instance_output_dir,
            domain_artifact,
            config.goal_source,
        )
        if existing is not None:
            return existing

    natural_belief_state = read_json(instance_dir / "belief_state.json")
    goal_specification = load_goal_specification(instance_dir, config.goal_source)

    init_translation = translate_lifted_initial_state(
        natural_belief_state,
        domain_artifact,
        engine=config.gpt_engine,
        reasoning_effort=config.reasoning_effort,
        max_attempts=config.gpt_max_attempts,
    )
    goal_translation = translate_lifted_goal_state(
        goal_specification["goal_input"],
        natural_belief_state,
        init_translation["problem_objects"],
        domain_artifact,
        init_translation["init_positive"],
        goal_source=config.goal_source,
        engine=config.gpt_engine,
        reasoning_effort=config.reasoning_effort,
        max_attempts=config.gpt_max_attempts,
    )
    problem_name = safe_problem_name(task_folder, plan_folder)
    problem_translation = generate_lifted_problem_pddl_with_gpt(
        domain_artifact=domain_artifact,
        problem_name=problem_name,
        problem_objects=init_translation["problem_objects"],
        init_positive=init_translation["init_positive"],
        init_negative=init_translation["init_negative"],
        goal_positive=goal_translation["goal_positive"],
        goal_negative=goal_translation["goal_negative"],
        engine=config.gpt_engine,
        reasoning_effort=config.reasoning_effort,
        max_attempts=config.gpt_max_attempts,
    )
    symbolic_init_goal = {
        "mode": "lifted_gpt_only",
        "goal_source": config.goal_source,
        "task_folder": task_folder,
        "plan_folder": plan_folder,
        "problem_name": problem_name,
        "language_goal": goal_specification["language_goal"],
        "natural_goal_state": goal_specification["natural_goal_state"],
        "natural_language_goal": goal_specification["natural_language_goal"],
        "natural_belief_state": natural_belief_state,
        "problem_objects": init_translation["problem_objects"],
        "init_positive": init_translation["init_positive"],
        "init_negative": init_translation["init_negative"],
        "goal_positive": goal_translation["goal_positive"],
        "goal_negative": goal_translation["goal_negative"],
        "init_rationale": init_translation.get("rationale", ""),
        "goal_rationale": goal_translation.get("rationale", ""),
        "init_translation_raw": init_translation.get("raw_response", {}),
        "goal_translation_raw": goal_translation.get("raw_response", {}),
        "problem_generation_raw": problem_translation.get("raw_response", {}),
        "problem_pddl": problem_translation["problem_pddl"],
    }
    write_json(instance_output_dir / "symbolic_init_goal.json", symbolic_init_goal)
    write_text(instance_output_dir / "problem.pddl", problem_translation["problem_pddl"])
    return symbolic_init_goal


def run_planner_for_problem(
    domain_pddl_path: Path,
    problem_pddl_path: Path,
    planner_timeout: int,
) -> Dict[str, Any]:
    from unified_planning.io import PDDLReader
    from unified_planning.shortcuts import OneshotPlanner

    try:
        problem = PDDLReader().parse_problem(str(domain_pddl_path), str(problem_pddl_path))
        with OneshotPlanner(name="fast-downward", problem_kind=problem.kind) as planner:
            result = planner.solve(problem, timeout=planner_timeout)
        status_name = getattr(result.status, "name", str(result.status))
        symbolic_plan = extract_plan_action_names(result.plan)
        symbolic_records = extract_plan_action_records(result.plan)
        return {
            "status": status_name,
            "solved": status_name in SOLVED_STATUSES and result.plan is not None,
            "symbolic_plan_action_sequence": symbolic_plan if status_name in SOLVED_STATUSES else [],
            "symbolic_plan_action_records": symbolic_records if status_name in SOLVED_STATUSES else [],
            "engine": "fast-downward",
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "solved": False,
            "symbolic_plan_action_sequence": [],
            "symbolic_plan_action_records": [],
            "engine": "fast-downward",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def get_selfrevision_evaluator():
    try:
        from scripts.playground.planner_world.evaluation import get_selfrevision_evaluation

        return get_selfrevision_evaluation
    except ModuleNotFoundError:
        repo_root = Path(__file__).resolve().parents[3]
        playground_dir = repo_root / "scripts" / "playground"
        if str(playground_dir) not in sys.path:
            sys.path.append(str(playground_dir))
        from planner_world.evaluation import get_selfrevision_evaluation

        return get_selfrevision_evaluation


def evaluate_prediction(
    predicted_plan: Sequence[str],
    ground_truth_plan: Sequence[str],
) -> Dict[str, Any]:
    evaluator = get_selfrevision_evaluator()
    evaluation = evaluator(
        img=None,
        goal=None,
        plan=list(predicted_plan),
        gt_plan=list(ground_truth_plan),
    )
    return {
        "Presence": evaluation.get("Presence", 0),
        "Extra Steps": evaluation.get("Extra Steps", 0),
        "Ordering": evaluation.get("Ordering", 0),
        "raw_evaluation": evaluation,
    }


def evaluate_prediction_safe(
    predicted_plan: Sequence[str],
    ground_truth_plan: Sequence[str],
) -> Dict[str, Any]:
    try:
        return evaluate_prediction(predicted_plan, ground_truth_plan)
    except Exception as exc:
        return {
            "Presence": 0,
            "Extra Steps": 0,
            "Ordering": 0,
            "raw_evaluation": {},
            "error": f"{type(exc).__name__}: {exc}",
        }


def render_prediction_safe(
    *,
    config: SymbolicPlanningConfig,
    domain_artifact: Mapping[str, Any],
    symbolic_action_records: Sequence[Mapping[str, Any]],
    language_goal: str,
) -> Dict[str, Any]:
    try:
        return translate_symbolic_plan_to_natural_with_gpt(
            domain_artifact=domain_artifact,
            symbolic_action_records=symbolic_action_records,
            natural_language_actions=domain_artifact.get("natural_language_actions", []),
            language_goal=language_goal,
            engine=config.gpt_engine,
            reasoning_effort=config.reasoning_effort,
            max_attempts=config.gpt_max_attempts,
        )
    except Exception as exc:
        return {
            "natural_action_sequence": [],
            "rationale": "",
            "raw_response": {},
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_single_instance(
    *,
    config: SymbolicPlanningConfig,
    domain_artifact: Mapping[str, Any],
    task_folder: str,
    plan_folder: str,
    instance_dir: Path,
) -> Dict[str, Any]:
    instance_output_dir = config.output_dir / task_folder / plan_folder
    instance_output_dir.mkdir(parents=True, exist_ok=True)
    goal_specification = load_goal_specification(instance_dir, config.goal_source)
    natural_goal = goal_specification["language_goal"]
    natural_goal_state = goal_specification["natural_goal_state"]
    gt_action_sequence = extract_ground_truth_action_sequence(instance_dir)

    try:
        symbolic_init_goal = generate_instance_problem(
            config=config,
            domain_artifact=domain_artifact,
            task_folder=task_folder,
            plan_folder=plan_folder,
            instance_dir=instance_dir,
            instance_output_dir=instance_output_dir,
        )
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        planning_result = {
            "status": "TRANSLATION_ERROR",
            "solved": False,
            "symbolic_plan_action_sequence": [],
            "symbolic_plan_action_records": [],
            "engine": "fast-downward",
            "error": error_message,
            "traceback": traceback.format_exc(),
            "pred_action_sequence": [],
            "gt_action_sequence": gt_action_sequence,
            "language_goal": natural_goal,
            "natural_goal_state": natural_goal_state,
            "natural_language_goal": goal_specification["natural_language_goal"],
            "plan_render_raw": {},
            "plan_render_rationale": "empty symbolic plan",
        }
        write_json(instance_output_dir / "planning_result.json", planning_result)
        write_json(instance_output_dir / "pred_action_sequence.json", [])
        write_json(instance_output_dir / "gt_action_sequence.json", gt_action_sequence)
        evaluation = {} if config.skip_evaluation else evaluate_prediction_safe([], gt_action_sequence)
        if evaluation:
            write_json(instance_output_dir / "evaluation.json", evaluation)
        return {
            "dataset_id": config.dataset_dir.name,
            "task_id": task_folder,
            "plan_folder": plan_folder,
            "instance_dir": str(instance_dir),
            "output_dir": str(instance_output_dir),
            "language_goal": natural_goal,
            "natural_goal_state": natural_goal_state,
            "natural_language_goal": goal_specification["natural_language_goal"],
            "planning_status": planning_result["status"],
            "planning_solved": False,
            "planning_error": error_message,
            "plan_render_error": None,
            "symbolic_plan_action_sequence": [],
            "symbolic_plan_action_records": [],
            "pred_action_sequence": [],
            "gt_action_sequence": gt_action_sequence,
            "evaluation": evaluation,
        }

    if config.skip_planning:
        planning_result: Dict[str, Any] = {
            "status": "SKIPPED",
            "solved": False,
            "symbolic_plan_action_sequence": [],
            "symbolic_plan_action_records": [],
            "engine": "fast-downward",
            "error": "Planning skipped by configuration",
        }
    else:
        planning_result = run_planner_for_problem(
            config.output_dir / "domain" / "domain.pddl",
            instance_output_dir / "problem.pddl",
            config.planner_timeout,
        )

    symbolic_plan = planning_result.get("symbolic_plan_action_sequence", []) or []
    symbolic_records = planning_result.get("symbolic_plan_action_records", []) or []
    render_result = render_prediction_safe(
        config=config,
        domain_artifact=domain_artifact,
        symbolic_action_records=symbolic_records,
        language_goal=symbolic_init_goal.get("language_goal", ""),
    )
    pred_action_sequence = render_result.get("natural_action_sequence", []) or []
    if render_result.get("error"):
        planning_result["plan_render_error"] = render_result["error"]

    if config.skip_evaluation:
        evaluation = {}
    else:
        evaluation = evaluate_prediction_safe(pred_action_sequence, gt_action_sequence)

    planning_result = {
        **planning_result,
        "pred_action_sequence": pred_action_sequence,
        "gt_action_sequence": gt_action_sequence,
        "language_goal": symbolic_init_goal.get("language_goal", ""),
        "natural_goal_state": symbolic_init_goal.get("natural_goal_state", []),
        "natural_language_goal": symbolic_init_goal.get("natural_language_goal", ""),
        "plan_render_raw": render_result.get("raw_response", {}),
        "plan_render_rationale": render_result.get("rationale", ""),
    }
    write_json(instance_output_dir / "planning_result.json", planning_result)
    write_json(instance_output_dir / "pred_action_sequence.json", pred_action_sequence)
    write_json(instance_output_dir / "gt_action_sequence.json", gt_action_sequence)
    if evaluation:
        write_json(instance_output_dir / "evaluation.json", evaluation)

    return {
        "dataset_id": config.dataset_dir.name,
        "task_id": task_folder,
        "plan_folder": plan_folder,
        "instance_dir": str(instance_dir),
        "output_dir": str(instance_output_dir),
        "language_goal": symbolic_init_goal.get("language_goal", ""),
        "natural_goal_state": symbolic_init_goal.get("natural_goal_state", []),
        "natural_language_goal": symbolic_init_goal.get("natural_language_goal", ""),
        "planning_status": planning_result.get("status"),
        "planning_solved": bool(planning_result.get("solved", False)),
        "planning_error": planning_result.get("error"),
        "plan_render_error": planning_result.get("plan_render_error"),
        "symbolic_plan_action_sequence": symbolic_plan,
        "symbolic_plan_action_records": symbolic_records,
        "pred_action_sequence": pred_action_sequence,
        "gt_action_sequence": gt_action_sequence,
        "evaluation": evaluation,
    }


def build_evaluation_summary(results: Sequence[Mapping[str, Any]], skip_evaluation: bool) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "num_examples": len(results),
        "num_solved": sum(1 for result in results if result.get("planning_solved")),
        "num_planning_errors": sum(1 for result in results if result.get("planning_error")),
        "per_folder": {},
    }
    if not skip_evaluation:
        for metric in ("Presence", "Extra Steps", "Ordering"):
            values = [
                float(result.get("evaluation", {}).get(metric, 0))
                for result in results
            ]
            summary[metric] = numeric_summary(values)

    folder_to_results: Dict[str, List[Mapping[str, Any]]] = {}
    for result in results:
        folder_to_results.setdefault(str(result["task_id"]), []).append(result)

    for folder, folder_results in sorted(folder_to_results.items()):
        folder_summary: Dict[str, Any] = {
            "num_examples": len(folder_results),
            "num_solved": sum(1 for result in folder_results if result.get("planning_solved")),
            "num_planning_errors": sum(1 for result in folder_results if result.get("planning_error")),
        }
        if not skip_evaluation:
            for metric in ("Presence", "Extra Steps", "Ordering"):
                folder_summary[metric] = numeric_summary(
                    [
                        float(result.get("evaluation", {}).get(metric, 0))
                        for result in folder_results
                    ]
                )
        summary["per_folder"][folder] = folder_summary
    return summary


def run_symbolic_planning_baseline(config: SymbolicPlanningConfig) -> Dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        config.output_dir / "run_config.json",
        {
            "dataset_dir": str(config.dataset_dir),
            "task_folders": list(config.task_folders),
            "output_dir": str(config.output_dir),
            "planner_timeout": config.planner_timeout,
            "max_instances": config.max_instances,
            "skip_evaluation": config.skip_evaluation,
            "force_regenerate_domain": config.force_regenerate_domain,
            "force_regenerate_instances": config.force_regenerate_instances,
            "skip_planning": config.skip_planning,
            "baseline_mode": "lifted_gpt_only",
            "domain_gpt_engine": config.domain_gpt_engine,
            "gpt_engine": config.gpt_engine,
            "domain_reasoning_effort": config.domain_reasoning_effort,
            "reasoning_effort": config.reasoning_effort,
            "domain_name": config.domain_name,
            "goal_source": config.goal_source,
            "extra_metadata": config.extra_metadata,
        },
    )

    if not config.skip_planning:
        check_unified_planning_available()

    domain_artifact = load_or_create_domain_artifacts(config)
    instances = discover_task_instances(
        config.dataset_dir,
        config.task_folders,
        max_instances=config.max_instances,
        goal_source=config.goal_source,
    )
    if not instances:
        raise RuntimeError("No task instances found for the requested folders")

    results: List[Dict[str, Any]] = []
    progress = tqdm(
        enumerate(instances, start=1),
        total=len(instances),
        desc="Symbolic planning instances",
        unit="instance",
    )
    for idx, (task_folder, plan_folder, instance_dir) in progress:
        progress.set_postfix_str(f"{idx}/{len(instances)} {task_folder}/{plan_folder}")
        result = run_single_instance(
            config=config,
            domain_artifact=domain_artifact,
            task_folder=task_folder,
            plan_folder=plan_folder,
            instance_dir=instance_dir,
        )
        results.append(result)
        write_results_jsonl(config.output_dir / config.results_filename, results)

    summary = build_evaluation_summary(results, skip_evaluation=config.skip_evaluation)
    write_json(config.output_dir / "evaluation_summary.json", summary)
    write_json(config.output_dir / "results.json", results)
    return {
        "summary": summary,
        "results": results,
        "domain_dir": str(config.output_dir / "domain"),
    }
