import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


PDDL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def normalize_pddl_name(name: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name).strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    if not normalized:
        normalized = "x"
    if not normalized[0].isalpha():
        normalized = f"x_{normalized}"
    return normalized


def ensure_pddl_name(name: str, *, label: str = "PDDL name") -> str:
    normalized = normalize_pddl_name(name)
    if not PDDL_NAME_RE.fullmatch(normalized):
        raise ValueError(f"{label} is not a supported PDDL name: {name!r}")
    return normalized


def safe_problem_name(task_folder: str, plan_folder: str) -> str:
    return ensure_pddl_name(f"{task_folder}_{plan_folder}", label="problem name")


def read_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def numeric_summary(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {"mean": mean, "std": math.sqrt(variance)}


def coerce_string_list(value: Any, *, label: str) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return [str(item).strip() for item in value if str(item).strip()]


def coerce_dict_list(value: Any, *, label: str) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    result: List[Dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"{label} entries must be objects")
        result.append(dict(item))
    return result


def _object_name_from_parameter(parameter: Any) -> str:
    if hasattr(parameter, "object"):
        try:
            obj = parameter.object()
            name = getattr(obj, "name", None)
            if name is not None:
                return str(name).strip().lower()
        except Exception:
            pass
    name = getattr(parameter, "name", None)
    if name is not None:
        return str(name).strip().lower()
    return str(parameter).strip().lower()


def extract_plan_action_names(plan: Any) -> List[str]:
    if plan is None:
        return []
    actions = getattr(plan, "actions", None)
    if actions is None:
        return []
    symbolic_actions: List[str] = []
    for action_instance in actions:
        action = getattr(action_instance, "action", None)
        name = getattr(action, "name", None)
        if name is None:
            name = str(action_instance).strip().split("(", 1)[0]
        symbolic_actions.append(str(name).strip().lower())
    return symbolic_actions


def extract_plan_action_records(plan: Any) -> List[Dict[str, Any]]:
    if plan is None:
        return []
    actions = getattr(plan, "actions", None)
    if actions is None:
        return []
    records: List[Dict[str, Any]] = []
    for action_instance in actions:
        action = getattr(action_instance, "action", None)
        name = getattr(action, "name", None)
        if name is None:
            name = str(action_instance).strip().split("(", 1)[0]
        schema = str(name).strip().lower()
        parameters = [
            _object_name_from_parameter(parameter)
            for parameter in getattr(action_instance, "actual_parameters", []) or []
        ]
        records.append(
            {
                "schema": schema,
                "parameters": parameters,
                "signature": format_action_signature(schema, parameters),
            }
        )
    return records


def format_action_signature(schema: str, parameters: Sequence[str]) -> str:
    return f"{str(schema).strip().lower()}({', '.join(str(p).strip().lower() for p in parameters)})"


def extract_ground_truth_action_sequence(instance_dir: Path) -> List[str]:
    sequence = read_json(Path(instance_dir) / "state_action_sequence.json")
    actions: List[str] = []
    for item in sequence:
        action = item.get("action", {}) or {}
        action_name = str(action.get("action_name", "")).strip()
        if not action_name or action_name.lower() == "goal is achieved":
            continue
        actions.append(action_name)
    return actions


def write_results_jsonl(path: Path, results: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
