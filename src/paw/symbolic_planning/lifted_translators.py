import json
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from .llm_translators import (
    DEFAULT_GPT_ENGINE,
    DEFAULT_REASONING_EFFORT,
    call_gpt_json,
)
from .pddl_utils import (
    coerce_dict_list,
    coerce_string_list,
    ensure_pddl_name,
    write_json,
    write_text,
)


LIFTED_DOMAIN_NAME = "boil_water_lifted"
DOMAIN_GPT_ENGINE = DEFAULT_GPT_ENGINE
ATOM_RE = re.compile(r"^\(([a-z][a-z0-9_]*)(?:\s+([a-z][a-z0-9_]*(?:\s+[a-z][a-z0-9_]*)*))?\)$")


def _json_blob(data: Any) -> str:
    return json.dumps(data, indent=4, ensure_ascii=False)


def _normalize_atom(atom: str) -> str:
    return re.sub(r"\s+", " ", str(atom).strip().lower())


def parse_pddl_atom(atom: str) -> Tuple[str, List[str]]:
    atom = _normalize_atom(atom)
    match = ATOM_RE.fullmatch(atom)
    if not match:
        raise ValueError(f"Invalid supported PDDL atom: {atom!r}")
    predicate = ensure_pddl_name(match.group(1), label="predicate name")
    args = [ensure_pddl_name(arg, label="object name") for arg in (match.group(2) or "").split()]
    return predicate, args


def normalize_pddl_atom(atom: str) -> str:
    predicate, args = parse_pddl_atom(atom)
    return f"({predicate}{(' ' + ' '.join(args)) if args else ''})"


def normalize_predicate_signatures(value: Any) -> List[Dict[str, Any]]:
    signatures: List[Dict[str, Any]] = []
    for entry in coerce_dict_list(value, label="predicate_signatures"):
        name = ensure_pddl_name(entry.get("name", ""), label="predicate name")
        parameters = coerce_string_list(entry.get("parameters", []), label=f"{name}.parameters")
        if "arity" in entry:
            arity = int(entry["arity"])
        else:
            arity = len(parameters)
        if arity < 0:
            raise ValueError(f"Predicate {name} has negative arity")
        if parameters and len(parameters) != arity:
            raise ValueError(f"Predicate {name} arity does not match parameters")
        signatures.append(
            {
                "name": name,
                "arity": arity,
                "parameters": parameters,
                "description": str(entry.get("description", "")).strip(),
            }
        )
    if not signatures:
        raise ValueError("GPT domain translator returned no predicate signatures")
    names = [entry["name"] for entry in signatures]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate predicate signatures in GPT domain artifact")
    return signatures


def normalize_action_schemas(value: Any) -> List[Dict[str, Any]]:
    schemas: List[Dict[str, Any]] = []
    for entry in coerce_dict_list(value, label="action_schemas"):
        name = ensure_pddl_name(entry.get("name", ""), label="action schema name")
        parameters = coerce_string_list(entry.get("parameters", []), label=f"{name}.parameters")
        schemas.append(
            {
                "name": name,
                "parameters": parameters,
                "description": str(entry.get("description", "")).strip(),
                "preconditions": coerce_string_list(entry.get("preconditions", []), label=f"{name}.preconditions"),
                "effects": coerce_string_list(entry.get("effects", []), label=f"{name}.effects"),
            }
        )
    if not schemas:
        raise ValueError("GPT domain translator returned no action schemas")
    names = [entry["name"] for entry in schemas]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate action schemas in GPT domain artifact")
    if not any(entry["parameters"] for entry in schemas):
        raise ValueError("Lifted baseline domain must include parameterized action schemas")
    return schemas


def predicate_arity_map(domain_artifact: Mapping[str, Any]) -> Dict[str, int]:
    return {
        ensure_pddl_name(entry["name"], label="predicate name"): int(entry["arity"])
        for entry in domain_artifact.get("predicate_signatures", [])
    }


def _parse_pddl_sexpr(text: str) -> Any:
    text = re.sub(r";.*", "", str(text))
    tokens = re.findall(r"\(|\)|[^\s()]+", text)
    index = 0

    def parse_one() -> Any:
        nonlocal index
        if index >= len(tokens):
            raise ValueError("Unexpected end of PDDL while parsing")
        token = tokens[index]
        index += 1
        if token == "(":
            values = []
            while index < len(tokens) and tokens[index] != ")":
                values.append(parse_one())
            if index >= len(tokens):
                raise ValueError("Unclosed PDDL list")
            index += 1
            return values
        if token == ")":
            raise ValueError("Unexpected ')' in PDDL")
        return token.lower()

    return parse_one()


def _effect_predicates_from_expr(expr: Any, *, negated: bool = False) -> Tuple[set[str], set[str]]:
    positive: set[str] = set()
    negative: set[str] = set()
    if not isinstance(expr, list) or not expr:
        return positive, negative
    head = str(expr[0]).lower()
    if head == "and":
        for child in expr[1:]:
            child_positive, child_negative = _effect_predicates_from_expr(child, negated=negated)
            positive.update(child_positive)
            negative.update(child_negative)
        return positive, negative
    if head == "not" and len(expr) >= 2:
        return _effect_predicates_from_expr(expr[1], negated=not negated)
    if head.startswith(":"):
        return positive, negative
    if negated:
        negative.add(ensure_pddl_name(head, label="effect predicate"))
    else:
        positive.add(ensure_pddl_name(head, label="effect predicate"))
    return positive, negative


def domain_effect_predicates(domain_artifact: Mapping[str, Any]) -> Tuple[set[str], set[str]]:
    parsed = _parse_pddl_sexpr(str(domain_artifact.get("domain_pddl", "")))
    positive: set[str] = set()
    negative: set[str] = set()
    for item in parsed:
        if not isinstance(item, list) or not item or item[0] != ":action":
            continue
        for index, token in enumerate(item):
            if token == ":effect" and index + 1 < len(item):
                item_positive, item_negative = _effect_predicates_from_expr(item[index + 1])
                positive.update(item_positive)
                negative.update(item_negative)
    return positive, negative


def reserved_problem_object_names(domain_artifact: Mapping[str, Any]) -> List[str]:
    names = {ensure_pddl_name(domain_artifact.get("domain_name", LIFTED_DOMAIN_NAME), label="domain name")}
    names.update(predicate_arity_map(domain_artifact).keys())
    names.update(
        ensure_pddl_name(entry["name"], label="action schema name")
        for entry in domain_artifact.get("action_schemas", [])
    )
    return sorted(names)


def validate_problem_objects(objects: Sequence[str], domain_artifact: Mapping[str, Any]) -> List[str]:
    normalized = [ensure_pddl_name(obj, label="object name") for obj in objects]
    if not normalized:
        raise ValueError("problem_objects must not be empty")
    duplicates = sorted({obj for obj in normalized if normalized.count(obj) > 1})
    if duplicates:
        raise ValueError(f"Duplicate problem object names: {duplicates}")
    reserved = set(reserved_problem_object_names(domain_artifact))
    conflicts = sorted(obj for obj in normalized if obj in reserved)
    if conflicts:
        raise ValueError(
            "Problem object names conflict with domain predicate/action/domain names: "
            f"{conflicts}. Rename the objects, for example by adding _obj, and update all atoms."
        )
    return sorted(normalized)


def validate_atoms(
    atoms: Sequence[str],
    *,
    domain_artifact: Mapping[str, Any],
    objects: Sequence[str],
    label: str,
) -> List[str]:
    arities = predicate_arity_map(domain_artifact)
    object_set = set(validate_problem_objects(objects, domain_artifact))
    normalized_atoms: List[str] = []
    for atom in atoms:
        normalized = normalize_pddl_atom(atom)
        predicate, args = parse_pddl_atom(normalized)
        if predicate not in arities:
            raise ValueError(f"{label} uses unknown predicate {predicate!r}: {atom!r}")
        if arities[predicate] != len(args):
            raise ValueError(
                f"{label} atom {atom!r} has arity {len(args)}, expected {arities[predicate]}"
            )
        missing_objects = [arg for arg in args if arg not in object_set]
        if missing_objects:
            raise ValueError(f"{label} atom {atom!r} uses unknown objects: {missing_objects}")
        normalized_atoms.append(normalized)
    return sorted(set(normalized_atoms))


def validate_goal_reachability(
    *,
    domain_artifact: Mapping[str, Any],
    init_positive: Sequence[str],
    goal_positive: Sequence[str],
    goal_negative: Sequence[str],
) -> None:
    init_set = set(init_positive)
    positive_effects, negative_effects = domain_effect_predicates(domain_artifact)
    unreachable_positive = []
    for atom in goal_positive:
        predicate, _ = parse_pddl_atom(atom)
        if atom not in init_set and predicate not in positive_effects:
            unreachable_positive.append(atom)
    unreachable_negative = []
    for atom in goal_negative:
        predicate, _ = parse_pddl_atom(atom)
        if atom in init_set and predicate not in negative_effects:
            unreachable_negative.append(atom)
    errors = []
    if unreachable_positive:
        errors.append(
            "positive goal atoms are not initially true and no domain action adds their predicates: "
            f"{unreachable_positive}"
        )
    if unreachable_negative:
        errors.append(
            "negative goal atoms are initially true and no domain action deletes their predicates: "
            f"{unreachable_negative}"
        )
    if errors:
        raise ValueError("; ".join(errors))


def validate_problem_pddl_parse(domain_artifact: Mapping[str, Any], problem_pddl: str) -> None:
    try:
        from unified_planning.io import PDDLReader
    except Exception:
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        domain_path = tmpdir_path / "domain.pddl"
        problem_path = tmpdir_path / "problem.pddl"
        domain_path.write_text(str(domain_artifact["domain_pddl"]), encoding="utf-8")
        problem_path.write_text(str(problem_pddl), encoding="utf-8")
        PDDLReader().parse_problem(str(domain_path), str(problem_path))


def call_gpt_json_until_valid(
    base_prompt: str,
    validator: Callable[[Dict[str, Any]], Dict[str, Any]],
    *,
    engine: str,
    reasoning_effort: str,
    max_attempts: int,
) -> Dict[str, Any]:
    validation_errors: List[str] = []
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        prompt = base_prompt
        if validation_errors:
            prompt += (
                "\n\nYour previous JSON response failed validation. Return a corrected "
                "complete JSON object. Do not repeat the validation error.\n"
                "Validation errors:\n"
                + "\n".join(f"- {error}" for error in validation_errors[-3:])
            )
        response = call_gpt_json(
            prompt,
            engine=engine,
            reasoning_effort=reasoning_effort,
            max_attempts=1,
        )
        try:
            return validator(response)
        except Exception as exc:
            last_error = exc
            validation_errors.append(str(exc))
            print(f"[symbolic_planning] GPT response validation failed on attempt {attempt + 1}: {exc}")
    raise RuntimeError(f"Failed to get a valid GPT response after {max_attempts} attempts") from last_error


def validate_lifted_domain_artifact(artifact: Mapping[str, Any]) -> Dict[str, Any]:
    if artifact.get("mode") != "lifted":
        raise ValueError("Lifted domain artifact must have mode='lifted'")
    domain_name = ensure_pddl_name(artifact.get("domain_name", LIFTED_DOMAIN_NAME), label="domain name")
    domain_pddl = str(artifact.get("domain_pddl", "")).strip()
    if not domain_pddl:
        raise ValueError("GPT domain translator returned empty domain_pddl")
    if f"(domain {domain_name})" not in domain_pddl.lower():
        raise ValueError(f"domain_pddl does not declare domain {domain_name!r}")
    predicates = normalize_predicate_signatures(artifact.get("predicate_signatures", []))
    actions = normalize_action_schemas(artifact.get("action_schemas", []))
    lower_domain = domain_pddl.lower()
    for predicate in predicates:
        if f"({predicate['name']}" not in lower_domain:
            raise ValueError(f"domain_pddl is missing predicate {predicate['name']}")
    for action in actions:
        if f"(:action {action['name']}" not in lower_domain:
            raise ValueError(f"domain_pddl is missing action schema {action['name']}")
    coverage = coerce_dict_list(artifact.get("natural_action_coverage", []), label="natural_action_coverage")
    return {
        **dict(artifact),
        "mode": "lifted",
        "domain_name": domain_name,
        "domain_pddl": domain_pddl + "\n",
        "predicate_signatures": predicates,
        "action_schemas": actions,
        "natural_action_coverage": coverage,
        "object_policy": str(artifact.get("object_policy", "")).strip(),
    }


def build_lifted_domain_translation_prompt(
    natural_language_actions: Sequence[Mapping[str, Any]],
    domain_name: str,
) -> str:
    return f"""
You are implementing the GPT-only Full Classical Symbolic Planner Baseline for
a robot task-planning dataset.

Convert the complete natural-language action catalog into a textbook lifted
classical PDDL domain. The output must be a reusable lifted domain: action
schemas have parameters, predicates have arguments, and repeated grounded
actions are abstracted into parameterized schemas. Do not create a grounded
zero-parameter action for every natural-language action, and do not preserve a
one-to-one action mapping.

PDDL constraints:
- Domain name must be exactly `{domain_name}`.
- Use only classical STRIPS plus negative preconditions:
  `(:requirements :strips :negative-preconditions)`.
- Use snake_case names for predicates, action schemas, variables, and objects.
- Prefer untyped PDDL; if type/class constraints are needed, express them as
  ordinary predicates and include their facts in each problem init.
- Encode negative preconditions/effects with `(not (...))`, not separate
  negative predicates.
- Every natural-language action's preconditions and effects must be covered by
  one or more lifted action schemas.

Natural-language action catalog:
{_json_blob(natural_language_actions)}

Return only a fenced JSON object with these keys:
- mode: "lifted"
- domain_name
- domain_pddl
- object_policy: short description of how problem objects should be inferred
- predicate_signatures: list of objects with name, parameters, arity, description
- action_schemas: list of objects with name, parameters, preconditions, effects, description
- natural_action_coverage: list of objects with natural_action_name, covered_by_schemas, notes
"""


def translate_lifted_domain_to_pddl(
    natural_language_actions: Sequence[Mapping[str, Any]],
    *,
    engine: str = DOMAIN_GPT_ENGINE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    domain_name: str = LIFTED_DOMAIN_NAME,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    domain_name = ensure_pddl_name(domain_name, label="domain name")
    prompt = build_lifted_domain_translation_prompt(natural_language_actions, domain_name)
    response = call_gpt_json(
        prompt,
        engine=engine,
        reasoning_effort=reasoning_effort,
        max_attempts=max_attempts,
    )
    artifact = validate_lifted_domain_artifact(
        {
            **response,
            "mode": "lifted",
            "domain_name": response.get("domain_name", domain_name),
            "natural_language_actions": list(natural_language_actions),
            "raw_response": response,
        }
    )
    return artifact


def build_lifted_initial_state_prompt(
    domain_artifact: Mapping[str, Any],
    natural_belief_state: Any,
) -> str:
    return f"""
Convert the natural-language belief state into a lifted PDDL problem object list
and initial state for this GPT-generated lifted domain.

Rules:
- Use only predicates from the generated domain artifact.
- Infer all problem objects needed for the task instance from the belief state,
  the domain's object policy, and the natural-language action catalog.
- Problem object names must not be identical to any domain predicate name,
  action schema name, or the domain name. These names are reserved:
  {reserved_problem_object_names(domain_artifact)}
- If a physical entity naturally has a reserved name, rename only the object by
  adding a suffix such as `_obj`, e.g. use `faucet_obj` with `(faucet faucet_obj)`.
  Use the renamed object consistently in every atom.
- Include positive static/classification facts in init_positive when the domain
  uses predicates such as `container`, `location`, `bottle`, or similar.
- Convert positive natural-language facts into positive PDDL atoms.
- Convert "It is not that X" facts into init_negative atoms; these are recorded
  for auditing and should not appear as negative facts in the PDDL :init block.
- Do not use the ground-truth action sequence or future states.

Generated domain artifact:
{_json_blob({k: v for k, v in domain_artifact.items() if k != "raw_response"})}

Natural-language belief_state.json:
{_json_blob(natural_belief_state)}

Return only a fenced JSON object with these keys:
- problem_objects: list of object names
- init_positive: list of positive PDDL atoms, e.g. "(at kettle sink)"
- init_negative: list of atoms known false, e.g. "(contains_water kettle)"
- unmapped: list of natural-language belief facts that could not be represented
- rationale
"""


def translate_lifted_initial_state(
    natural_belief_state: Any,
    domain_artifact: Mapping[str, Any],
    *,
    engine: str = DEFAULT_GPT_ENGINE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    def validate_response(response: Dict[str, Any]) -> Dict[str, Any]:
        objects = validate_problem_objects(
            coerce_string_list(response.get("problem_objects"), label="problem_objects"),
            domain_artifact,
        )
        init_positive = validate_atoms(
            coerce_string_list(response.get("init_positive"), label="init_positive"),
            domain_artifact=domain_artifact,
            objects=objects,
            label="init_positive",
        )
        init_negative = validate_atoms(
            coerce_string_list(response.get("init_negative"), label="init_negative"),
            domain_artifact=domain_artifact,
            objects=objects,
            label="init_negative",
        )
        unmapped = coerce_string_list(response.get("unmapped"), label="unmapped")
        if unmapped:
            raise ValueError(f"Lifted initial-state translator left unmapped facts: {unmapped}")
        return {
            "problem_objects": objects,
            "init_positive": init_positive,
            "init_negative": init_negative,
            "unmapped": [],
            "rationale": str(response.get("rationale", "")).strip(),
            "raw_response": response,
        }

    return call_gpt_json_until_valid(
        build_lifted_initial_state_prompt(domain_artifact, natural_belief_state),
        validate_response,
        engine=engine,
        reasoning_effort=reasoning_effort,
        max_attempts=max_attempts,
    )


def build_lifted_goal_prompt(
    domain_artifact: Mapping[str, Any],
    natural_goal_specification: Any,
    natural_belief_state: Any,
    problem_objects: Sequence[str],
    init_positive: Sequence[str],
    goal_source: str,
) -> str:
    if goal_source == "goal_from_action_sequence":
        goal_description = """
The goal specification is an imperative natural-language task instruction from
goal_from_action_sequence.json. Convert the intended final condition of that
instruction into symbolic goal literals. Encode what should be true/false in the
final state, not the action sequence required to get there.
"""
        goal_label = "Natural-language imperative goal instruction"
    else:
        goal_description = """
The goal specification is a natural-language final state from the last
state-action pair in state_action_sequence.json. Encode the facts that should
hold in that final state.
"""
        goal_label = "Natural-language final goal state"
    return f"""
Convert the provided natural-language goal specification into lifted PDDL goal
literals for this GPT-generated lifted domain.

Rules:
- Use only predicates from the generated domain artifact.
- Use only the provided problem objects.
- Do not introduce new predicates or new objects.
- Return positive goal atoms in goal_positive.
- Return atoms that must be false in goal_negative; the problem generator will
  write these as `(not atom)` in the PDDL goal.
- Goal source: {goal_source}
{goal_description.strip()}
- Some final-state sentences can describe derived/closure facts. If a fluent is
  not directly achievable in the generated domain, express the goal with
  achievable supporting predicates instead of requiring the unreachable fluent.
- Do not use ground-truth action names or intermediate states.

Generated domain artifact:
{_json_blob({k: v for k, v in domain_artifact.items() if k != "raw_response"})}

Problem objects:
{_json_blob(list(problem_objects))}

Initial positive atoms:
{_json_blob(list(init_positive))}

Natural-language initial belief state:
{_json_blob(natural_belief_state)}

{goal_label}:
{_json_blob(natural_goal_specification)}

Return only a fenced JSON object with keys goal_positive, goal_negative, rationale.
"""


def translate_lifted_goal_state(
    natural_goal_specification: Any,
    natural_belief_state: Any,
    problem_objects: Sequence[str],
    domain_artifact: Mapping[str, Any],
    init_positive: Sequence[str],
    *,
    goal_source: str = "state_action_sequence_last_state",
    engine: str = DEFAULT_GPT_ENGINE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    problem_objects = validate_problem_objects(problem_objects, domain_artifact)

    def validate_response(response: Dict[str, Any]) -> Dict[str, Any]:
        goal_positive = validate_atoms(
            coerce_string_list(response.get("goal_positive"), label="goal_positive"),
            domain_artifact=domain_artifact,
            objects=problem_objects,
            label="goal_positive",
        )
        goal_negative = validate_atoms(
            coerce_string_list(response.get("goal_negative"), label="goal_negative"),
            domain_artifact=domain_artifact,
            objects=problem_objects,
            label="goal_negative",
        )
        validate_goal_reachability(
            domain_artifact=domain_artifact,
            init_positive=init_positive,
            goal_positive=goal_positive,
            goal_negative=goal_negative,
        )
        return {
            "goal_positive": goal_positive,
            "goal_negative": goal_negative,
            "rationale": str(response.get("rationale", "")).strip(),
            "raw_response": response,
        }

    return call_gpt_json_until_valid(
        build_lifted_goal_prompt(
            domain_artifact,
            natural_goal_specification,
            natural_belief_state,
            problem_objects,
            init_positive,
            goal_source,
        ),
        validate_response,
        engine=engine,
        reasoning_effort=reasoning_effort,
        max_attempts=max_attempts,
    )


def build_lifted_problem_prompt(
    *,
    domain_artifact: Mapping[str, Any],
    problem_name: str,
    problem_objects: Sequence[str],
    init_positive: Sequence[str],
    init_negative: Sequence[str],
    goal_positive: Sequence[str],
    goal_negative: Sequence[str],
) -> str:
    return f"""
Generate a valid PDDL problem file for this GPT-generated lifted PDDL domain.

Rules:
- Problem name must be exactly `{problem_name}`.
- Domain name must be exactly `{domain_artifact["domain_name"]}`.
- Use exactly the provided problem_objects in the PDDL `:objects` section.
- The object names have already been chosen to avoid domain predicate/action
  name conflicts. Preserve them exactly.
- `:init` must contain init_positive atoms only. Do not write negative init facts;
  init_negative is provided only for audit and closed-world reasoning.
- `:goal` must be a conjunction of goal_positive atoms plus `(not atom)` for
  each goal_negative atom.
- Do not add, remove, rename, or rewrite init/goal atoms.

Generated domain PDDL:
```pddl
{domain_artifact["domain_pddl"]}
```

problem_objects:
{_json_blob(list(problem_objects))}

init_positive:
{_json_blob(list(init_positive))}

init_negative:
{_json_blob(list(init_negative))}

goal_positive:
{_json_blob(list(goal_positive))}

goal_negative:
{_json_blob(list(goal_negative))}

Return only a fenced JSON object with keys:
- problem_pddl
- problem_objects
- init_positive
- goal_positive
- goal_negative
"""


def generate_lifted_problem_pddl_with_gpt(
    *,
    domain_artifact: Mapping[str, Any],
    problem_name: str,
    problem_objects: Sequence[str],
    init_positive: Sequence[str],
    init_negative: Sequence[str],
    goal_positive: Sequence[str],
    goal_negative: Sequence[str],
    engine: str = DEFAULT_GPT_ENGINE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    problem_name = ensure_pddl_name(problem_name, label="problem name")
    problem_objects = validate_problem_objects(problem_objects, domain_artifact)

    def validate_response(response: Dict[str, Any]) -> Dict[str, Any]:
        returned_objects = validate_problem_objects(
            coerce_string_list(response.get("problem_objects", problem_objects), label="problem_objects"),
            domain_artifact,
        )
        returned_init = validate_atoms(
            coerce_string_list(response.get("init_positive", init_positive), label="init_positive"),
            domain_artifact=domain_artifact,
            objects=returned_objects,
            label="returned init_positive",
        )
        returned_goal_positive = validate_atoms(
            coerce_string_list(response.get("goal_positive", goal_positive), label="goal_positive"),
            domain_artifact=domain_artifact,
            objects=returned_objects,
            label="returned goal_positive",
        )
        returned_goal_negative = validate_atoms(
            coerce_string_list(response.get("goal_negative", goal_negative), label="goal_negative"),
            domain_artifact=domain_artifact,
            objects=returned_objects,
            label="returned goal_negative",
        )
        if set(returned_objects) != set(problem_objects):
            raise ValueError("Lifted problem generator changed problem_objects")
        if set(returned_init) != set(init_positive):
            raise ValueError("Lifted problem generator changed init_positive")
        if set(returned_goal_positive) != set(goal_positive):
            raise ValueError("Lifted problem generator changed goal_positive")
        if set(returned_goal_negative) != set(goal_negative):
            raise ValueError("Lifted problem generator changed goal_negative")
        problem_pddl = str(response.get("problem_pddl", "")).strip()
        if not problem_pddl:
            raise ValueError("Lifted problem generator did not return problem_pddl")
        validate_problem_pddl_parse(domain_artifact, problem_pddl)
        return {
            "problem_pddl": problem_pddl + "\n",
            "problem_objects": returned_objects,
            "init_positive": returned_init,
            "goal_positive": returned_goal_positive,
            "goal_negative": returned_goal_negative,
            "raw_response": response,
        }

    return call_gpt_json_until_valid(
        build_lifted_problem_prompt(
            domain_artifact=domain_artifact,
            problem_name=problem_name,
            problem_objects=problem_objects,
            init_positive=init_positive,
            init_negative=init_negative,
            goal_positive=goal_positive,
            goal_negative=goal_negative,
        ),
        validate_response,
        engine=engine,
        reasoning_effort=reasoning_effort,
        max_attempts=max_attempts,
    )


def build_lifted_plan_render_prompt(
    *,
    domain_artifact: Mapping[str, Any],
    symbolic_action_records: Sequence[Mapping[str, Any]],
    natural_language_actions: Sequence[Mapping[str, Any]],
    language_goal: str,
) -> str:
    return f"""
Render a symbolic lifted planner result into natural-language action names for
the PAW LLM evaluation grader.

Rules:
- Input symbolic actions are grounded action instances from the generated PDDL
  domain.
- Convert each symbolic action instance into one concise natural-language action
  description.
- Prefer wording from the natural-language action catalog when a symbolic step
  clearly corresponds to one of those actions.
- The sequence length should match the symbolic action sequence length.
- Do not add explanatory text to the action list.

Natural-language goal state summary:
{language_goal}

Generated domain action schema metadata:
{_json_blob(domain_artifact.get("action_schemas", []))}

Natural-language action catalog:
{_json_blob(natural_language_actions)}

Symbolic action records:
{_json_blob(list(symbolic_action_records))}

Return only a fenced JSON object with keys:
- natural_action_sequence: list of strings
- rationale
"""


def translate_symbolic_plan_to_natural_with_gpt(
    *,
    domain_artifact: Mapping[str, Any],
    symbolic_action_records: Sequence[Mapping[str, Any]],
    natural_language_actions: Sequence[Mapping[str, Any]],
    language_goal: str,
    engine: str = DEFAULT_GPT_ENGINE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    if not symbolic_action_records:
        return {"natural_action_sequence": [], "rationale": "empty symbolic plan", "raw_response": {}}
    response = call_gpt_json(
        build_lifted_plan_render_prompt(
            domain_artifact=domain_artifact,
            symbolic_action_records=symbolic_action_records,
            natural_language_actions=natural_language_actions,
            language_goal=language_goal,
        ),
        engine=engine,
        reasoning_effort=reasoning_effort,
        max_attempts=max_attempts,
    )
    natural_actions = coerce_string_list(
        response.get("natural_action_sequence"),
        label="natural_action_sequence",
    )
    if len(natural_actions) != len(symbolic_action_records):
        raise ValueError(
            "GPT plan renderer returned a natural action sequence with length "
            f"{len(natural_actions)} for {len(symbolic_action_records)} symbolic actions"
        )
    return {
        "natural_action_sequence": natural_actions,
        "rationale": str(response.get("rationale", "")).strip(),
        "raw_response": response,
    }


def save_lifted_domain_artifacts(output_dir, domain_artifact: Mapping[str, Any]) -> None:
    write_text(output_dir / "domain.pddl", domain_artifact["domain_pddl"])
    write_json(output_dir / "lifted_domain_translation.json", domain_artifact)
    write_json(output_dir / "predicate_signatures.json", domain_artifact["predicate_signatures"])
    write_json(output_dir / "action_schemas.json", domain_artifact["action_schemas"])
    write_json(output_dir / "natural_action_coverage.json", domain_artifact["natural_action_coverage"])
