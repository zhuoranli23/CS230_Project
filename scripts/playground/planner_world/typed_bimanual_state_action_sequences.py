"""CPU-only typed-bimanual planner fine-tuning data generation.

This module intentionally has no planner, torch, or Unsloth imports.  It turns
validated final domain-generation artifacts into total Boolean assignments over
each video's trajectory-relevant fluents and capability-conditioned training
examples.
"""

import copy
import hashlib
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from paw.foundation_model.gpt import (
    DEFAULT_GPT_ENGINE,
    DEFAULT_GPT_REASONING_EFFORT,
    get_chat_completions,
)
from paw.foundation_model.parsing import parse_json


TYPED_TRAJECTORY_VERSION = "general-purpose-typed-bimanual-trajectory-v2"
TYPED_SUBSEQUENCE_VERSION = "general-purpose-typed-bimanual-subsequences-v2"
GOAL_ACTION = {
    "action_name": "goal is achieved",
    "precondition": [],
    "effect": [],
}


TYPED_FORWARD_REPAIR_PROMPT = r"""
You are a precise state-set editor for symbolic task planning under partial
observability. Predicates are opaque, case-sensitive strings.

# Inputs
- S_prev: the previous partial state.
- O_required: predicates that must hold in the next state.

# Required construction
Step 1. Start from S_prev (inertia).
Step 2. Add every O_required predicate verbatim.
Step 3. Remove a predicate from S_prev only when it conflicts with an
O_required predicate. A conflict can be an exact positive/negative pair or two
mutually exclusive values of the same entity/property/relation.
Food is a generalized identity that may denote multiple portions, so distinct
food-location predicates are not mutually exclusive. Preserve every unaffected
food-location predicate. Remove one only when O_required contains its exact
positive/negative opposite.
Step 4. Never invent, paraphrase, normalize, merge, or reorder predicates.
Step 5. Review the result. Every removal must have exactly one conflict record
whose kept predicate is in O_required. If any rule fails, correct the result
before returning it.

Negation has only this form: "It is not that [positive clause]."

# Examples
S_prev = ["The cabinet is open.", "The tray is on the counter."]
O_required = ["It is not that the cabinet is open."]
Correct result removes only "The cabinet is open." and preserves the tray fact.

S_prev = ["The package is on the shelf.", "The lamp is on."]
O_required = ["The package is on the table."]
Correct result records a semantic location conflict, removes the shelf fact,
adds the table fact, and preserves the lamp fact.

# Output
Return one fenced JSON object with exactly these fields:
```json
{{
  "state_new": ["..."],
  "added": ["..."],
  "removed": ["..."],
  "conflicts_resolved": [
    {{"kept": "...", "removed": "...", "reason": "explicit negation conflict | semantic conflict"}}
  ]
}}
```

S_prev:
{state_prev}

O_required:
{required}

Previous-attempt feedback (empty on the first attempt):
{feedback}
"""


TYPED_BACKWARD_REFINEMENT_PROMPT = r"""
You reconstruct an earlier partial symbolic state using later-state evidence.
This is retrospective state completion, not reverse action execution.
Predicates are opaque, case-sensitive strings and may only be selected from the
provided candidates.

# Inputs
- action: the forward action A_i.
- forward_state: S_i produced by the validated forward pass. It is immutable.
- next_refined_state: the already refined S_(i+1).
- candidates: stable candidate IDs. A later_state candidate may propagate only
  if action does not establish, delete, or semantically affect it. An
  effect_opposite candidate may be added only when it is a valid pre-action
  opposite of a net effect established by action.
- allowed_predicates: the affirmative base-predicate vocabulary. A state may
  use either an affirmative base or its canonical "It is not that ..." form.

# Required process
Step 1. Classify every candidate exactly once as "propagate" or "blocked".
Step 2. Preserve every forward_state predicate verbatim.
Step 3. Append propagated candidates in candidate order, without duplicates.
Step 4. Block action effects, their opposites when supplied as later-state
evidence, and mutually exclusive values affected by the action.
Step 5. Do not invent, paraphrase, or infer any predicate outside candidates.
Step 6. Food is a generalized identity that may denote multiple portions.
  Food may therefore be in/on multiple locations simultaneously. Never block a
  food-location predicate merely because another food-location predicate is
  established. Block it only when the action specifically affects that
  predicate's referenced location or relation.
Step 7. The result must assign exactly one positive or negated literal to every
  trajectory fluent. Review all candidates and self-correct before output.

# Examples
Action: turn lamp on; effect: "The lamp is on."
Later candidate "The cup is on the table." -> propagate (unaffected).
Later candidate "The lamp is on." -> blocked (established by this action).
Effect-opposite candidate "It is not that the lamp is on." -> propagate when
it is the permitted pre-action opposite and does not conflict with forward_state.

Action: move parcel from shelf to table.
Later candidate "The parcel is on the table." -> blocked.
Later candidate "The door is open." -> propagate.

# Output
Return one fenced JSON object with exactly these fields:
```json
{{
  "state_previous_refined": ["..."],
  "candidate_decisions": [
    {{"candidate_id": "C000", "decision": "propagate | blocked", "reason": "..."}}
  ]
}}
```

Action:
{action}

Forward state:
{forward_state}

Next refined state:
{next_state}

Candidates:
{candidates}

Allowed predicates:
{allowed_predicates}

Previous-attempt feedback (empty on the first attempt):
{feedback}
"""


TYPED_SLICE_GOAL_PROMPT = r"""
Infer one concise task goal for each supplied action sequence. The goal should
describe the intended outcome, not list execution steps. Use only the supplied
action_name, precondition, and effect fields.

Hard rules:
- Return every slice_id exactly once.
- Do not mention hands, hand count, manuality, coordination, simultaneity,
  parallelism, or execution variants.
- Do not invent an unsupported purpose.
- Use one clear sentence ending with a period.
- Review every result and self-correct before output.

Example input action sequence:
1. open cabinet; 2. place mug in cabinet
Example goal: "Store the mug in the cabinet."

Return one fenced JSON object:
```json
{{
  "goals": [
    {{"slice_id": "S000_002", "language_goal": "Store the mug in the cabinet."}}
  ]
}}
```

Slices:
{slices}

Previous-attempt feedback (empty on the first attempt):
{feedback}
"""


class TypedTrajectoryError(RuntimeError):
    pass


def _dedupe(items):
    return list(dict.fromkeys(items))


def _json_dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as file:
        json.dump(value, file, indent=2)
        file.write("\n")
    os.replace(temporary, path)


def _json_load(path):
    with open(path) as file:
        return json.load(file)


def _sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value):
    return _sha256_bytes(value.encode("utf-8"))


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prompt_hash():
    return _sha256_text(
        TYPED_FORWARD_REPAIR_PROMPT
        + TYPED_BACKWARD_REFINEMENT_PROMPT
        + TYPED_SLICE_GOAL_PROMPT
    )


def _parse_timestamp(value, label="timestamp"):
    if not isinstance(value, str):
        raise TypedTrajectoryError(f"{label} must be a string")
    match = re.fullmatch(r"(\d+):([0-5]?\d(?:\.\d+)?)", value.strip())
    if not match:
        raise TypedTrajectoryError(f"Invalid {label}: {value!r}")
    seconds = int(match.group(1)) * 60 + float(match.group(2))
    if seconds < 0:
        raise TypedTrajectoryError(f"Negative {label}: {value!r}")
    return seconds


def _is_uncoordinated_wrapper(operator):
    return isinstance(operator, dict) and set(operator) == {
        "bimanual_action_definition",
        "sequential_unimanual_action_definitions",
    }


def _top_level_definition(operator):
    if _is_uncoordinated_wrapper(operator):
        return copy.deepcopy(operator["bimanual_action_definition"])
    return copy.deepcopy(operator)


def _definition_objects(operator):
    if _is_uncoordinated_wrapper(operator):
        return [
            operator["bimanual_action_definition"],
            *operator["sequential_unimanual_action_definitions"],
        ]
    return [operator]


def _reconstruction_action(operator):
    action = _top_level_definition(operator)
    if _is_uncoordinated_wrapper(operator):
        nested = operator["sequential_unimanual_action_definitions"]
        action["precondition"] = _dedupe(
            action["precondition"] + nested[0]["precondition"]
        )
        action["effect"] = _dedupe(
            action["effect"] + nested[-1]["effect"]
        )
    return action


def _trajectory_fluent_universe(operators, predicate_catalog):
    used = {
        _literal_base(predicate)
        for operator in operators
        for definition in _definition_objects(operator)
        for field in ("precondition", "effect")
        for predicate in definition[field]
    }
    missing = sorted(used - set(predicate_catalog))
    if missing:
        raise TypedTrajectoryError(
            "Trajectory actions use base predicates absent from the domain catalog: "
            + repr(missing[:5])
        )
    return [predicate for predicate in predicate_catalog if predicate in used]


def _action_triple(action):
    return (
        action.get("action_name"),
        tuple(action.get("precondition", [])),
        tuple(action.get("effect", [])),
    )


def _planning_action(action):
    result = {
        "action_name": action["action_name"],
        "manuality": action["manuality"],
        "precondition": copy.deepcopy(action["precondition"]),
        "effect": copy.deepcopy(action["effect"]),
    }
    if action.get("manuality") == "bimanual":
        result["bimanual_type"] = action["bimanual_type"]
    return result


def _validate_definition(action, label):
    errors = []
    if not isinstance(action, dict):
        return [f"{label} must be an object"]
    required = {"action_name", "manuality", "precondition", "effect"}
    missing = sorted(required - set(action))
    if missing:
        errors.append(f"{label} missing fields {missing}")
        return errors
    if not isinstance(action["action_name"], str) or not action["action_name"].strip():
        errors.append(f"{label}.action_name must be non-empty")
    if action["manuality"] not in {"unimanual", "bimanual"}:
        errors.append(f"{label}.manuality is invalid")
    for field in ("precondition", "effect"):
        values = action.get(field)
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            errors.append(f"{label}.{field} must be a list of non-empty strings")
        elif len(values) != len(set(values)):
            errors.append(f"{label}.{field} contains duplicates")
        elif any(_is_hand_predicate(value) for value in values):
            errors.append(f"{label}.{field} contains a hand predicate")
    if action.get("manuality") == "bimanual":
        if action.get("bimanual_type") not in {"coordinated", "uncoordinated"}:
            errors.append(f"{label}.bimanual_type is invalid")
    elif "bimanual_type" in action:
        errors.append(f"{label} unimanual action has bimanual_type")
    return errors


def _validate_typed_operator(operator, label):
    if _is_uncoordinated_wrapper(operator):
        errors = _validate_definition(
            operator["bimanual_action_definition"], f"{label}.parent"
        )
        parent = operator["bimanual_action_definition"]
        if parent.get("manuality") != "bimanual" or parent.get("bimanual_type") != "uncoordinated":
            errors.append(f"{label}.parent must be uncoordinated bimanual")
        nested = operator["sequential_unimanual_action_definitions"]
        if not isinstance(nested, list) or len(nested) != 2:
            errors.append(f"{label} must contain exactly two nested definitions")
            return errors
        hands = []
        for index, action in enumerate(nested):
            errors.extend(_validate_definition(action, f"{label}.nested[{index}]"))
            if action.get("manuality") != "unimanual":
                errors.append(f"{label}.nested[{index}] must be unimanual")
            hands.append(action.get("source_hand"))
        if set(hands) != {"left", "right"}:
            errors.append(f"{label} nested source hands must cover left and right")
        return errors
    errors = _validate_definition(operator, label)
    if operator.get("manuality") == "bimanual" and operator.get("bimanual_type") != "coordinated":
        errors.append(f"{label} flat bimanual action must be coordinated")
    return errors


def _is_hand_predicate(predicate):
    return bool(re.search(r"\b(left|right|both)?\s*hands?\b", predicate, re.I))


def _negation_parts(predicate):
    prefix = "It is not that "
    stripped = predicate.strip()
    if stripped.startswith(prefix):
        clause = stripped[len(prefix):].strip()
        return True, clause.rstrip(".").casefold()
    return False, stripped.rstrip(".").casefold()


def _literal_base(predicate):
    if not isinstance(predicate, str) or not predicate.strip():
        raise TypedTrajectoryError("Predicate literal must be a non-empty string")
    literal = predicate.strip()
    prefix = "It is not that "
    if literal.startswith(prefix):
        literal = literal[len(prefix):].strip()
        if not literal:
            raise TypedTrajectoryError("Negated literal is missing its affirmative clause")
        literal = literal[0].upper() + literal[1:]
    return literal


def _negated_literal(affirmative_base):
    base = _literal_base(affirmative_base)
    clause = base[0].lower() + base[1:]
    return f"It is not that {clause}"


def _opposite_literal(predicate):
    negative, _ = _negation_parts(predicate)
    base = _literal_base(predicate)
    return base if negative else _negated_literal(base)


def _literal_allowed(predicate, predicate_catalog):
    return _literal_base(predicate) in set(predicate_catalog)


def _state_assignment_map(state):
    assignments = {}
    duplicates = []
    for literal in state:
        base = _literal_base(literal)
        if base in assignments:
            duplicates.append((base, assignments[base], literal))
        assignments[base] = literal
    return assignments, duplicates


def _validate_total_state(state, fluent_universe, label):
    errors = []
    assignments, duplicates = _state_assignment_map(state)
    if duplicates:
        errors.append(f"{label} assigns more than one literal to a fluent")
    universe = set(fluent_universe)
    if set(assignments) != universe:
        missing = sorted(universe - set(assignments))
        extra = sorted(set(assignments) - universe)
        errors.append(
            f"{label} is not a total trajectory-fluent assignment: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    if len(state) != len(fluent_universe):
        errors.append(
            f"{label} size {len(state)} does not equal fluent-universe size "
            f"{len(fluent_universe)}"
        )
    return errors


def _are_explicit_opposites(first, second):
    first_negative, first_clause = _negation_parts(first)
    second_negative, second_clause = _negation_parts(second)
    return first_clause == second_clause and first_negative != second_negative


def _state_contradictions(state):
    conflicts = []
    for index, first in enumerate(state):
        for second in state[index + 1:]:
            if _are_explicit_opposites(first, second):
                conflicts.append((first, second))
    return conflicts


def _opposite_in_catalog(predicate, predicate_catalog):
    base = _literal_base(predicate)
    if base not in set(predicate_catalog):
        return None
    return _opposite_literal(predicate)


def _model_json_call(
    prompt_template,
    prompt_values,
    validator,
    label,
    writer_engine,
    reasoning_effort,
    max_attempts,
):
    feedback = ""
    last_error = "no response"
    for attempt in range(1, max_attempts + 1):
        prompt = prompt_template.format(feedback=feedback, **prompt_values)
        try:
            response = get_chat_completions(
                [{"role": "user", "content": prompt}],
                engine=writer_engine,
                reasoning_effort=reasoning_effort,
            )[0]
            candidate = parse_json(response)
            errors = validator(candidate)
            if not errors:
                return candidate, {
                    "attempt_count": attempt,
                    "validation_feedback": feedback,
                }
            last_error = "; ".join(errors)
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
        feedback = (
            "The previous attempt was rejected. Correct all of these issues: "
            + last_error
        )
        print(f"[{label}] attempt {attempt} rejected: {last_error}")
    raise TypedTrajectoryError(
        f"{label} failed after {max_attempts} attempts: {last_error}"
    )


def validate_forward_result(state_prev, required, result):
    errors = []
    if not isinstance(result, dict):
        return ["response must be an object"]
    required_keys = {"state_new", "added", "removed", "conflicts_resolved"}
    if set(result) != required_keys:
        errors.append(f"response fields must be exactly {sorted(required_keys)}")
        return errors
    for field in ("state_new", "added", "removed", "conflicts_resolved"):
        if not isinstance(result[field], list):
            errors.append(f"{field} must be a list")
    if errors:
        return errors
    state_new = result["state_new"]
    added = result["added"]
    removed = result["removed"]
    if any(not isinstance(value, str) for value in state_new + added + removed):
        errors.append("state_new, added, and removed must contain only strings")
        return errors
    for field, values in (("state_new", state_new), ("added", added), ("removed", removed)):
        if len(values) != len(set(values)):
            errors.append(f"{field} contains duplicates")
    prev_set = set(state_prev)
    required_set = set(required)
    new_set = set(state_new)
    removed_set = set(removed)
    added_set = set(added)
    if not required_set.issubset(new_set):
        errors.append("state_new is missing required predicates")
    if not new_set.issubset(prev_set | required_set):
        errors.append("state_new invents predicates")
    if added_set != new_set - prev_set:
        errors.append("added does not equal state_new minus state_prev")
    if removed_set != prev_set - new_set:
        errors.append("removed does not equal state_prev minus state_new")
    expected_state_set = (prev_set - removed_set) | required_set
    if new_set != expected_state_set:
        errors.append("state_new violates inertia or required-predicate insertion")
    if _state_contradictions(state_new):
        errors.append("state_new contains an explicit polarity contradiction")
    conflict_records = result["conflicts_resolved"]
    recorded_removed = []
    for index, record in enumerate(conflict_records):
        if not isinstance(record, dict) or set(record) != {"kept", "removed", "reason"}:
            errors.append(f"conflicts_resolved[{index}] has invalid schema")
            continue
        if record["kept"] not in required_set:
            errors.append(f"conflicts_resolved[{index}].kept is not required")
        if record["removed"] not in removed_set:
            errors.append(f"conflicts_resolved[{index}].removed is not removed")
        if record["reason"] not in {"explicit negation conflict", "semantic conflict"}:
            errors.append(f"conflicts_resolved[{index}].reason is invalid")
        removed_food_location = _food_location_reference(record.get("removed", ""))
        kept_food_location = _food_location_reference(record.get("kept", ""))
        if (
            removed_food_location is not None
            and kept_food_location is not None
            and not _are_explicit_opposites(
                record.get("removed", ""), record.get("kept", "")
            )
        ):
            errors.append(
                f"conflicts_resolved[{index}] incorrectly treats distinct "
                "food-location fluents as mutually exclusive"
            )
        recorded_removed.append(record["removed"])
    if len(recorded_removed) != len(set(recorded_removed)):
        errors.append("a removed predicate has multiple conflict records")
    if set(recorded_removed) != removed_set:
        errors.append("every removal must have exactly one conflict record")
    for removed_predicate in removed_set:
        matching = [
            record for record in conflict_records
            if isinstance(record, dict) and record.get("removed") == removed_predicate
        ]
        if matching and matching[0].get("reason") == "explicit negation conflict":
            if not _are_explicit_opposites(removed_predicate, matching[0].get("kept", "")):
                errors.append("an explicit-negation conflict record is not an opposite pair")
    return errors


def _run_forward_repair(
    state_prev,
    required,
    writer_engine,
    reasoning_effort,
    max_attempts,
    label,
):
    if len(state_prev) != len(set(state_prev)) or len(required) != len(set(required)):
        raise TypedTrajectoryError(f"{label} received duplicate predicates")
    if _state_contradictions(required):
        raise TypedTrajectoryError(f"{label} required observations contradict each other")
    return _model_json_call(
        TYPED_FORWARD_REPAIR_PROMPT,
        {
            "state_prev": json.dumps(state_prev, indent=2),
            "required": json.dumps(required, indent=2),
        },
        lambda result: validate_forward_result(state_prev, required, result),
        label,
        writer_engine,
        reasoning_effort,
        max_attempts,
    )


def _build_backward_candidates(
    forward_state,
    next_refined_state,
    action,
    predicate_catalog,
):
    candidates = []
    seen = set()
    for predicate in next_refined_state:
        if predicate in forward_state or predicate in seen:
            continue
        candidates.append(
            {
                "candidate_id": f"C{len(candidates):03d}",
                "predicate": predicate,
                "source": "later_state",
            }
        )
        seen.add(predicate)
    for effect in action["effect"]:
        opposite = _opposite_in_catalog(effect, predicate_catalog)
        if opposite is None or opposite in forward_state or opposite in seen:
            continue
        candidates.append(
            {
                "candidate_id": f"C{len(candidates):03d}",
                "predicate": opposite,
                "source": "effect_opposite",
                "opposes_effect": effect,
            }
        )
        seen.add(opposite)
    return candidates


def _food_location_reference(predicate):
    base = _literal_base(predicate)
    match = re.fullmatch(r"The food is (?:in|on) the (.+)\.", base)
    return match.group(1).casefold() if match else None


def validate_backward_result(
    forward_state,
    next_refined_state,
    action,
    predicate_catalog,
    candidates,
    result,
    fluent_universe=None,
):
    errors = []
    if not isinstance(result, dict) or set(result) != {
        "state_previous_refined",
        "candidate_decisions",
    }:
        return ["response fields must be state_previous_refined and candidate_decisions"]
    state = result["state_previous_refined"]
    decisions = result["candidate_decisions"]
    if not isinstance(state, list) or any(not isinstance(value, str) for value in state):
        errors.append("state_previous_refined must be a string list")
        return errors
    if len(state) != len(set(state)):
        errors.append("state_previous_refined contains duplicates")
    if not isinstance(decisions, list):
        errors.append("candidate_decisions must be a list")
        return errors
    candidate_by_id = {candidate["candidate_id"]: candidate for candidate in candidates}
    decision_by_id = {}
    for index, decision in enumerate(decisions):
        if not isinstance(decision, dict) or set(decision) != {
            "candidate_id",
            "decision",
            "reason",
        }:
            errors.append(f"candidate_decisions[{index}] has invalid schema")
            continue
        candidate_id = decision["candidate_id"]
        if candidate_id not in candidate_by_id:
            errors.append(f"unknown candidate ID {candidate_id!r}")
        if candidate_id in decision_by_id:
            errors.append(f"duplicate candidate ID {candidate_id!r}")
        if decision["decision"] not in {"propagate", "blocked"}:
            errors.append(f"invalid decision for {candidate_id!r}")
        if not isinstance(decision["reason"], str) or not decision["reason"].strip():
            errors.append(f"empty reason for {candidate_id!r}")
        decision_by_id[candidate_id] = decision
    if set(decision_by_id) != set(candidate_by_id):
        errors.append("every candidate ID must be classified exactly once")
    propagated = []
    for candidate in candidates:
        decision = decision_by_id.get(candidate["candidate_id"])
        if decision and decision.get("decision") == "propagate":
            propagated.append(candidate["predicate"])
            if candidate["source"] == "later_state":
                if candidate["predicate"] in action["effect"] or any(
                    _are_explicit_opposites(candidate["predicate"], effect)
                    for effect in action["effect"]
                ):
                    errors.append(
                        f"affected later-state candidate {candidate['candidate_id']} was propagated"
                    )
            elif candidate["source"] == "effect_opposite":
                if not any(
                    _are_explicit_opposites(candidate["predicate"], effect)
                    for effect in action["effect"]
                ):
                    errors.append(
                        f"illegal effect-opposite candidate {candidate['candidate_id']}"
                    )
        if decision and candidate["source"] == "later_state":
            food_reference = _food_location_reference(candidate["predicate"])
            if food_reference is not None:
                action_text = json.dumps(action, sort_keys=True).casefold()
                if (
                    food_reference not in action_text
                    and decision.get("decision") != "propagate"
                ):
                    errors.append(
                        "unaffected multi-location food candidate "
                        f"{candidate['candidate_id']} must propagate"
                    )
    expected_state = _dedupe(forward_state + propagated)
    if state != expected_state:
        errors.append(
            "state_previous_refined must equal forward_state plus propagated candidates in candidate order"
        )
    if not set(forward_state).issubset(state):
        errors.append("backward refinement removed a forward-state predicate")
    if not set(action["precondition"]).issubset(state):
        errors.append("backward state is missing an action precondition")
    if not all(_literal_allowed(predicate, predicate_catalog) for predicate in state):
        errors.append("backward state contains a predicate outside the allowed catalog")
    if _state_contradictions(state):
        errors.append("backward state contains an explicit polarity contradiction")
    allowed_additions = {candidate["predicate"] for candidate in candidates}
    if not (set(state) - set(forward_state)).issubset(allowed_additions):
        errors.append("backward state contains an invented addition")
    if not all(
        _literal_allowed(predicate, predicate_catalog)
        for predicate in next_refined_state
    ):
        errors.append("next refined state contains an unknown predicate")
    if fluent_universe is not None:
        errors.extend(_validate_total_state(state, fluent_universe, "backward state"))
        errors.extend(
            _validate_total_state(
                next_refined_state,
                fluent_universe,
                "next refined state",
            )
        )
    return errors


def _run_backward_refinement(
    forward_state,
    next_refined_state,
    action,
    predicate_catalog,
    writer_engine,
    reasoning_effort,
    max_attempts,
    label,
    fluent_universe=None,
):
    candidates = _build_backward_candidates(
        forward_state,
        next_refined_state,
        action,
        predicate_catalog,
    )
    result, audit = _model_json_call(
        TYPED_BACKWARD_REFINEMENT_PROMPT,
        {
            "action": json.dumps(action, indent=2),
            "forward_state": json.dumps(forward_state, indent=2),
            "next_state": json.dumps(next_refined_state, indent=2),
            "candidates": json.dumps(candidates, indent=2),
            "allowed_predicates": json.dumps(predicate_catalog, indent=2),
        },
        lambda candidate: validate_backward_result(
            forward_state,
            next_refined_state,
            action,
            predicate_catalog,
            candidates,
            candidate,
            fluent_universe,
        ),
        label,
        writer_engine,
        reasoning_effort,
        max_attempts,
    )
    audit["candidates"] = candidates
    return result, audit


def validate_complete_trajectory(
    trajectory,
    source_operators,
    semantics,
    predicate_catalog,
):
    errors = []
    if not isinstance(trajectory, dict):
        return ["trajectory must be an object"]
    required = {
        "video_name",
        "states",
        "actions",
        "reconstruction_actions",
        "state_fluent_universe",
        "typed_action_sources",
        "step_times",
        "forward_audits",
        "backward_audits",
    }
    missing = sorted(required - set(trajectory))
    if missing:
        return [f"trajectory missing fields {missing}"]
    states = trajectory["states"]
    actions = trajectory["actions"]
    reconstruction_actions = trajectory["reconstruction_actions"]
    fluent_universe = trajectory["state_fluent_universe"]
    sources = trajectory["typed_action_sources"]
    if len(actions) != len(source_operators):
        errors.append("action count does not match source operators")
    if not isinstance(reconstruction_actions, list) or len(reconstruction_actions) != len(actions):
        errors.append("reconstruction action count mismatch")
        return errors
    if not isinstance(fluent_universe, list) or len(fluent_universe) != len(set(fluent_universe)):
        errors.append("state fluent universe must be a unique list")
        return errors
    if len(states) != len(actions) + 1:
        errors.append("state count must equal action count plus one")
    if len(sources) != len(source_operators):
        errors.append("typed source count mismatch")
    if sources != source_operators:
        errors.append("typed action sources were mutated")
    expected_actions = [_top_level_definition(operator) for operator in source_operators]
    if actions != expected_actions:
        errors.append("top-level actions do not exactly match source parent definitions")
    expected_reconstruction_actions = [
        _reconstruction_action(operator) for operator in source_operators
    ]
    if reconstruction_actions != expected_reconstruction_actions:
        errors.append("reconstruction actions do not match typed boundary semantics")
    expected_universe = _trajectory_fluent_universe(
        source_operators, predicate_catalog
    )
    if fluent_universe != expected_universe:
        errors.append("state fluent universe is stale or invalid")
    if len(semantics) != len(actions):
        errors.append("semantic/action count mismatch")
    if len(trajectory["step_times"]) != len(states):
        errors.append("step_times count mismatch")
    if len(trajectory["forward_audits"]) != len(states):
        errors.append("forward audit count mismatch")
    if len(trajectory["backward_audits"]) != len(states):
        errors.append("backward audit count mismatch")
    if len(trajectory["step_times"]) == len(states) and semantics:
        expected_times = _step_times(semantics)
        if trajectory["step_times"] != expected_times:
            errors.append("step_times do not match semantic action boundaries")
    for index, state in enumerate(states):
        if not isinstance(state, list) or any(not isinstance(value, str) for value in state):
            errors.append(f"state {index} is not a string list")
            continue
        if len(state) != len(set(state)):
            errors.append(f"state {index} contains duplicates")
        if not all(_literal_allowed(predicate, predicate_catalog) for predicate in state):
            errors.append(f"state {index} contains unknown predicates")
        if any(_is_hand_predicate(predicate) for predicate in state):
            errors.append(f"state {index} contains a hand predicate")
        if _state_contradictions(state):
            errors.append(f"state {index} contains an explicit contradiction")
        errors.extend(_validate_total_state(state, fluent_universe, f"state {index}"))
    for index, action in enumerate(actions):
        errors.extend(_validate_definition(action, f"actions[{index}]"))
        if index < len(states) - 1:
            if not set(action["precondition"]).issubset(states[index]):
                errors.append(f"action {index} preconditions are absent from S_{index}")
            if not set(action["effect"]).issubset(states[index + 1]):
                errors.append(f"action {index} effects are absent from S_{index + 1}")
        if _is_uncoordinated_wrapper(source_operators[index]):
            if action.get("bimanual_type") != "uncoordinated":
                errors.append(f"action {index} lost its uncoordinated parent")
            if any(
                _action_triple(action) == _action_triple(nested)
                for nested in source_operators[index]["sequential_unimanual_action_definitions"]
            ):
                errors.append(f"action {index} incorrectly uses a nested demonstration action")
    if len(trajectory["forward_audits"]) == len(states):
        forward_states = []
        for state_index, audit in enumerate(trajectory["forward_audits"]):
            if not isinstance(audit, dict) or not isinstance(audit.get("state_new"), list):
                errors.append(f"forward audit {state_index} is invalid")
                forward_states.append([])
                continue
            forward_states.append(audit["state_new"])
            if state_index == 0:
                if audit["state_new"] != reconstruction_actions[0]["precondition"]:
                    errors.append("initial forward state is not the first action precondition")
            else:
                required_observations = copy.deepcopy(
                    reconstruction_actions[state_index - 1]["effect"]
                )
                if state_index < len(actions):
                    required_observations = _dedupe(
                        required_observations
                        + reconstruction_actions[state_index]["precondition"]
                    )
                forward_result = {
                    key: audit.get(key)
                    for key in (
                        "state_new",
                        "added",
                        "removed",
                        "conflicts_resolved",
                    )
                }
                errors.extend(
                    f"forward audit {state_index}: {error}"
                    for error in validate_forward_result(
                        forward_states[state_index - 1],
                        required_observations,
                        forward_result,
                    )
                )
            if not set(audit["state_new"]).issubset(states[state_index]):
                errors.append(
                    f"backward-refined state {state_index} does not contain its forward state"
                )
        if (
            len(trajectory["backward_audits"]) == len(states)
            and len(forward_states) == len(states)
        ):
            for action_index, action in enumerate(actions):
                audit = trajectory["backward_audits"][action_index]
                if not isinstance(audit, dict) or not isinstance(audit.get("candidates"), list):
                    errors.append(f"backward audit {action_index} is invalid")
                    continue
                backward_result = {
                    key: audit.get(key)
                    for key in ("state_previous_refined", "candidate_decisions")
                }
                errors.extend(
                    f"backward audit {action_index}: {error}"
                    for error in validate_backward_result(
                        forward_states[action_index],
                        states[action_index + 1],
                        reconstruction_actions[action_index],
                        predicate_catalog,
                        audit["candidates"],
                        backward_result,
                        fluent_universe,
                    )
                )
                if backward_result["state_previous_refined"] != states[action_index]:
                    errors.append(f"backward audit {action_index} does not reconstruct S_{action_index}")
    return errors


def _load_validated_inputs(
    data_dir,
    segmentation_version_name,
    operator_version_name,
    video_names,
):
    try:
        from scripts.playground.segment import (
            _load_validated_typed_action_visualization_artifacts,
        )
    except ImportError as error:
        raise TypedTrajectoryError(
            "Could not import the final typed artifact auditor from segment.py"
        ) from error
    artifacts = _load_validated_typed_action_visualization_artifacts(
        data_dir,
        segmentation_version_name,
        operator_version_name,
    )
    semantic_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)
    available = set(artifacts["actions_by_video"])
    selected = sorted(video_names or available)
    missing = sorted(set(selected) - available)
    if missing:
        raise TypedTrajectoryError(f"Unknown requested videos: {missing}")
    records = {}
    for video_name in selected:
        semantic_path = os.path.join(semantic_dir, f"{video_name}.json")
        action_path = os.path.join(operator_dir, f"{video_name}_action_unified.json")
        semantics = _json_load(semantic_path)
        operators = artifacts["actions_by_video"][video_name]
        if len(semantics) != len(operators):
            raise TypedTrajectoryError(f"{video_name} semantic/action count mismatch")
        for index, operator in enumerate(operators):
            errors = _validate_typed_operator(operator, f"{video_name}[{index}]")
            if errors:
                raise TypedTrajectoryError("; ".join(errors))
            start = _parse_timestamp(semantics[index].get("start_time"), "start_time")
            end = _parse_timestamp(semantics[index].get("end_time"), "end_time")
            if end < start:
                raise TypedTrajectoryError(f"{video_name}[{index}] ends before it starts")
        records[video_name] = {
            "operators": copy.deepcopy(operators),
            "semantics": semantics,
            "semantic_path": semantic_path,
            "action_path": action_path,
        }
    return artifacts, records


def _input_fingerprints(
    data_dir,
    segmentation_version_name,
    operator_version_name,
    records,
):
    operator_dir = os.path.join(data_dir, operator_version_name)
    result = {
        "action_unification_manifest": _sha256_file(
            os.path.join(operator_dir, "action_unification_manifest.json")
        ),
        "unified_actions": _sha256_file(
            os.path.join(operator_dir, "unified_actions.json")
        ),
        "unified_action_predicates": _sha256_file(
            os.path.join(operator_dir, "unified_action_predicates.json")
        ),
        "videos": {},
    }
    for video_name, record in sorted(records.items()):
        frame_dir = os.path.join(data_dir, f"{video_name}_processed")
        metadata_path = os.path.join(frame_dir, "extraction_metadata.json")
        frame_files = sorted(Path(frame_dir).glob("frame_*.jpg"))
        if not frame_files:
            raise TypedTrajectoryError(f"No extracted frames found for {video_name}")
        result["videos"][video_name] = {
            "semantic": _sha256_file(record["semantic_path"]),
            "action_unified": _sha256_file(record["action_path"]),
            "frame_count": len(frame_files),
            "extraction_metadata": (
                _sha256_file(metadata_path) if os.path.exists(metadata_path) else None
            ),
        }
    return result


def _step_times(semantics):
    times = [_parse_timestamp(item["start_time"], "start_time") for item in semantics]
    times.append(_parse_timestamp(semantics[-1]["end_time"], "end_time"))
    return times


def _initial_forward_audit(state):
    return {
        "state_new": copy.deepcopy(state),
        "added": copy.deepcopy(state),
        "removed": [],
        "conflicts_resolved": [],
        "initialization": "first action preconditions",
    }


def _reconstruct_complete_trajectory(
    video_name,
    operators,
    semantics,
    predicate_catalog,
    writer_engine,
    reasoning_effort,
    max_attempts,
):
    actions = [_top_level_definition(operator) for operator in operators]
    reconstruction_actions = [
        _reconstruction_action(operator) for operator in operators
    ]
    fluent_universe = _trajectory_fluent_universe(
        operators, predicate_catalog
    )
    if not actions:
        raise TypedTrajectoryError(f"{video_name} has no actions")
    forward_states = [copy.deepcopy(reconstruction_actions[0]["precondition"])]
    forward_audits = [_initial_forward_audit(forward_states[0])]
    for state_index in range(1, len(actions) + 1):
        required = copy.deepcopy(
            reconstruction_actions[state_index - 1]["effect"]
        )
        if state_index < len(actions):
            required = _dedupe(
                required + reconstruction_actions[state_index]["precondition"]
            )
        result, audit = _run_forward_repair(
            forward_states[-1],
            required,
            writer_engine,
            reasoning_effort,
            max_attempts,
            f"{video_name} forward S_{state_index}",
        )
        forward_states.append(result["state_new"])
        forward_audits.append({**result, **audit, "required": required})

    refined_states = [None] * (len(actions) + 1)
    backward_audits = [None] * (len(actions) + 1)
    refined_states[-1] = copy.deepcopy(forward_states[-1])
    terminal_errors = _validate_total_state(
        refined_states[-1], fluent_universe, "terminal forward state"
    )
    if terminal_errors:
        raise TypedTrajectoryError(
            f"{video_name} cannot initialize total-state backward pass: "
            + "; ".join(terminal_errors)
        )
    backward_audits[-1] = {"terminal": True, "state_previous_refined": refined_states[-1]}
    for action_index in range(len(actions) - 1, -1, -1):
        result, audit = _run_backward_refinement(
            forward_states[action_index],
            refined_states[action_index + 1],
            reconstruction_actions[action_index],
            predicate_catalog,
            writer_engine,
            reasoning_effort,
            max_attempts,
            f"{video_name} backward S_{action_index}",
            fluent_universe,
        )
        refined_states[action_index] = result["state_previous_refined"]
        backward_audits[action_index] = {**result, **audit}

    trajectory = {
        "video_name": video_name,
        "states": refined_states,
        "actions": actions,
        "reconstruction_actions": reconstruction_actions,
        "state_fluent_universe": fluent_universe,
        "typed_action_sources": copy.deepcopy(operators),
        "step_times": _step_times(semantics),
        "forward_audits": forward_audits,
        "backward_audits": backward_audits,
    }
    errors = validate_complete_trajectory(
        trajectory,
        operators,
        semantics,
        predicate_catalog,
    )
    if errors:
        raise TypedTrajectoryError(
            f"{video_name} complete trajectory audit failed: {'; '.join(errors)}"
        )
    return trajectory


def _frame_files(data_dir, video_name):
    frame_dir = Path(data_dir) / f"{video_name}_processed"
    files = sorted(frame_dir.glob("frame_*.jpg"))
    if not files:
        raise TypedTrajectoryError(f"No frames found in {frame_dir}")
    return files


def _frame_for_time(frame_files, seconds, fps):
    index = max(0, min(len(frame_files) - 1, int(round(seconds * fps))))
    return frame_files[index], index


def _write_complete_video(stage_root, data_dir, video_name, trajectory, fps):
    video_dir = Path(stage_root) / video_name
    video_dir.mkdir(parents=True, exist_ok=True)
    _json_dump(video_dir / "trajectory.json", trajectory)
    frames = _frame_files(data_dir, video_name)
    actions = trajectory["actions"]
    for step_index, state in enumerate(trajectory["states"]):
        step_dir = video_dir / f"plan_step_{step_index:03d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        frame_path, frame_index = _frame_for_time(
            frames, trajectory["step_times"][step_index], fps
        )
        shutil.copy2(frame_path, step_dir / "img_current_observation.png")
        gt_action = actions[step_index] if step_index < len(actions) else GOAL_ACTION
        typed_source = (
            trajectory["typed_action_sources"][step_index]
            if step_index < len(actions)
            else None
        )
        _json_dump(step_dir / "belief_state.json", state)
        _json_dump(
            step_dir / "forward_state.json",
            trajectory["forward_audits"][step_index]["state_new"],
        )
        _json_dump(
            step_dir / "forward_pass_result.json",
            trajectory["forward_audits"][step_index],
        )
        _json_dump(
            step_dir / "backward_pass_result.json",
            trajectory["backward_audits"][step_index],
        )
        _json_dump(step_dir / "gt_action.json", gt_action)
        _json_dump(step_dir / "typed_action_source.json", typed_source)
        _json_dump(step_dir / "action_history.json", actions[:step_index])
        _json_dump(
            step_dir / "step_metadata.json",
            {
                "video_name": video_name,
                "step_index": step_index,
                "timestamp_seconds": trajectory["step_times"][step_index],
                "frame_index": frame_index,
                "frame_source": str(frame_path),
                "is_terminal": step_index == len(actions),
            },
        )


def _expected_complete_manifest(
    data_dir,
    segmentation_version_name,
    operator_version_name,
    video_names,
    fps,
    writer_engine,
    reasoning_effort,
    max_attempts,
    fingerprints,
):
    return {
        "version": TYPED_TRAJECTORY_VERSION,
        "data_dir": os.path.abspath(data_dir),
        "segmentation_version_name": segmentation_version_name,
        "operator_version_name": operator_version_name,
        "video_names": sorted(video_names),
        "fps": fps,
        "writer_engine": writer_engine,
        "reasoning_effort": reasoning_effort,
        "max_attempts": max_attempts,
        "prompt_hash": _prompt_hash(),
        "input_fingerprints": fingerprints,
    }


def _validate_complete_output(
    output_dir,
    expected_manifest,
    records,
    predicate_catalog,
):
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        return ["missing complete manifest"]
    manifest = _json_load(manifest_path)
    for key, value in expected_manifest.items():
        if manifest.get(key) != value:
            return [f"complete manifest mismatch for {key}"]
    summaries = manifest.get("videos")
    if not isinstance(summaries, dict) or set(summaries) != set(records):
        return ["complete manifest video summaries mismatch"]
    errors = []
    required_step_files = {
        "belief_state.json",
        "forward_state.json",
        "forward_pass_result.json",
        "backward_pass_result.json",
        "gt_action.json",
        "typed_action_source.json",
        "action_history.json",
        "img_current_observation.png",
        "step_metadata.json",
    }
    for video_name, record in sorted(records.items()):
        video_dir = output_dir / video_name
        trajectory_path = video_dir / "trajectory.json"
        if not trajectory_path.exists():
            errors.append(f"{video_name} missing trajectory.json")
            continue
        trajectory = _json_load(trajectory_path)
        errors.extend(
            f"{video_name}: {error}"
            for error in validate_complete_trajectory(
                trajectory,
                record["operators"],
                record["semantics"],
                predicate_catalog,
            )
        )
        for step_index in range(len(record["operators"]) + 1):
            step_dir = video_dir / f"plan_step_{step_index:03d}"
            missing = [name for name in required_step_files if not (step_dir / name).exists()]
            if missing:
                errors.append(f"{video_name} step {step_index} missing {missing}")
                continue
            expected_action = (
                trajectory["actions"][step_index]
                if step_index < len(trajectory["actions"])
                else GOAL_ACTION
            )
            expected_source = (
                trajectory["typed_action_sources"][step_index]
                if step_index < len(trajectory["actions"])
                else None
            )
            comparisons = {
                "belief_state.json": trajectory["states"][step_index],
                "forward_state.json": trajectory["forward_audits"][step_index]["state_new"],
                "forward_pass_result.json": trajectory["forward_audits"][step_index],
                "backward_pass_result.json": trajectory["backward_audits"][step_index],
                "gt_action.json": expected_action,
                "typed_action_source.json": expected_source,
                "action_history.json": trajectory["actions"][:step_index],
            }
            for filename, expected in comparisons.items():
                if _json_load(step_dir / filename) != expected:
                    errors.append(f"{video_name} step {step_index} stale {filename}")
            metadata = _json_load(step_dir / "step_metadata.json")
            if metadata.get("step_index") != step_index:
                errors.append(f"{video_name} step {step_index} metadata index mismatch")
            if metadata.get("timestamp_seconds") != trajectory["step_times"][step_index]:
                errors.append(f"{video_name} step {step_index} metadata timestamp mismatch")
        summary = summaries.get(video_name, {})
        if summary.get("action_count") != len(record["operators"]):
            errors.append(f"{video_name} manifest action count mismatch")
        if summary.get("state_count") != len(record["operators"]) + 1:
            errors.append(f"{video_name} manifest state count mismatch")
    return errors


def _atomic_commit_directory(stage_dir, output_dir):
    stage_dir = Path(stage_dir)
    output_dir = Path(output_dir)
    backup = output_dir.with_name(output_dir.name + ".backup")
    if backup.exists():
        shutil.rmtree(backup)
    if output_dir.exists():
        os.replace(output_dir, backup)
    try:
        os.replace(stage_dir, output_dir)
    except Exception:
        if backup.exists() and not output_dir.exists():
            os.replace(backup, output_dir)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def _validated_max_concurrency(max_concurrency):
    if not isinstance(max_concurrency, int) or isinstance(max_concurrency, bool):
        raise TypedTrajectoryError("max_concurrency must be a positive integer")
    if max_concurrency < 1:
        raise TypedTrajectoryError("max_concurrency must be a positive integer")
    return max_concurrency


def _complete_video_summary(trajectory, operators):
    return {
        "action_count": len(trajectory["actions"]),
        "state_count": len(trajectory["states"]),
        "uncoordinated_parent_count": sum(
            _is_uncoordinated_wrapper(operator) for operator in operators
        ),
        "coordinated_parent_count": sum(
            not _is_uncoordinated_wrapper(operator)
            and operator.get("manuality") == "bimanual"
            for operator in operators
        ),
    }


def generate_typed_bimanual_complete_state_action_sequences(
    *,
    data_dir,
    segmentation_version_name,
    operator_version_name,
    output_dir,
    video_names=None,
    new_fps=20,
    writer_engine=DEFAULT_GPT_ENGINE,
    reasoning_effort=DEFAULT_GPT_REASONING_EFFORT,
    max_attempts=20,
    max_concurrency=1,
):
    """Reconstruct validated top-level trajectories with forward/backward passes."""
    max_concurrency = _validated_max_concurrency(max_concurrency)
    artifacts, records = _load_validated_inputs(
        data_dir,
        segmentation_version_name,
        operator_version_name,
        video_names,
    )
    predicate_catalog = artifacts["predicate_catalog"]
    fingerprints = _input_fingerprints(
        data_dir,
        segmentation_version_name,
        operator_version_name,
        records,
    )
    expected_manifest = _expected_complete_manifest(
        data_dir,
        segmentation_version_name,
        operator_version_name,
        records,
        new_fps,
        writer_engine,
        reasoning_effort,
        max_attempts,
        fingerprints,
    )
    if os.path.exists(output_dir):
        errors = _validate_complete_output(
            output_dir, expected_manifest, records, predicate_catalog
        )
        if not errors:
            print(f"Validated complete trajectory output; skipping: {output_dir}")
            return output_dir
        print("Existing complete output is stale or invalid: " + "; ".join(errors[:5]))

    stage_dir = str(Path(output_dir).with_name(Path(output_dir).name + ".staging"))
    checkpoint_path = Path(stage_dir) / "checkpoint_manifest.json"
    if Path(stage_dir).exists():
        checkpoint = _json_load(checkpoint_path) if checkpoint_path.exists() else None
        if not isinstance(checkpoint, dict) or checkpoint.get("expected") != expected_manifest:
            shutil.rmtree(stage_dir)
    Path(stage_dir).mkdir(parents=True, exist_ok=True)
    checkpoint = (
        _json_load(checkpoint_path)
        if checkpoint_path.exists()
        else {"expected": expected_manifest, "completed_videos": []}
    )
    completed = set(checkpoint.get("completed_videos", []))
    summaries = {}
    pending = []
    for video_name, record in sorted(records.items()):
        stage_video = Path(stage_dir) / video_name
        if video_name in completed and (stage_video / "trajectory.json").exists():
            candidate = _json_load(stage_video / "trajectory.json")
            if not validate_complete_trajectory(
                candidate,
                record["operators"],
                record["semantics"],
                predicate_catalog,
            ):
                trajectory = candidate
            else:
                completed.remove(video_name)
                shutil.rmtree(stage_video, ignore_errors=True)
                trajectory = None
        else:
            trajectory = None
        if trajectory is not None:
            summaries[video_name] = _complete_video_summary(
                trajectory, record["operators"]
            )
            print(f"Resuming validated complete trajectory for {video_name}")
        else:
            pending.append((video_name, record))

    def reconstruct_and_write(video_name, record):
        trajectory = _reconstruct_complete_trajectory(
            video_name,
            record["operators"],
            record["semantics"],
            predicate_catalog,
            writer_engine,
            reasoning_effort,
            max_attempts,
        )
        _write_complete_video(stage_dir, data_dir, video_name, trajectory, new_fps)
        return video_name, trajectory

    with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
        futures = {
            executor.submit(reconstruct_and_write, video_name, record): (
                video_name,
                record,
            )
            for video_name, record in pending
        }
        for future in as_completed(futures):
            video_name, record = futures[future]
            _, trajectory = future.result()
            completed.add(video_name)
            summaries[video_name] = _complete_video_summary(
                trajectory, record["operators"]
            )
            checkpoint["completed_videos"] = sorted(completed)
            _json_dump(checkpoint_path, checkpoint)
            print(f"Completed validated trajectory for {video_name}")

    summaries = dict(sorted(summaries.items()))
    manifest = {
        **expected_manifest,
        "generation_max_concurrency": max_concurrency,
        "videos": summaries,
    }
    _json_dump(Path(stage_dir) / "manifest.json", manifest)
    checkpoint_path.unlink(missing_ok=True)
    errors = _validate_complete_output(
        stage_dir, expected_manifest, records, predicate_catalog
    )
    if errors:
        raise TypedTrajectoryError(
            "Complete output failed final audit: " + "; ".join(errors[:10])
        )
    _atomic_commit_directory(stage_dir, output_dir)
    print(f"Saved typed complete trajectories to {output_dir}")
    return output_dir


def _goal_action_view(action):
    return {
        "action_name": action["action_name"],
        "precondition": copy.deepcopy(action["precondition"]),
        "effect": copy.deepcopy(action["effect"]),
    }


def validate_goal_batch(expected_ids, result):
    errors = []
    if not isinstance(result, dict) or set(result) != {"goals"}:
        return ["goal response must contain exactly the goals field"]
    goals = result["goals"]
    if not isinstance(goals, list):
        return ["goals must be a list"]
    by_id = {}
    leakage_pattern = re.compile(
        r"\b(hand|hands|unimanual|bimanual|coordinat(?:e|ed|ion)|"
        r"simultaneous(?:ly)?|parallel|execution variant)\b",
        re.I,
    )
    for index, item in enumerate(goals):
        if not isinstance(item, dict) or set(item) != {"slice_id", "language_goal"}:
            errors.append(f"goals[{index}] has invalid schema")
            continue
        slice_id = item["slice_id"]
        goal = item["language_goal"]
        if slice_id in by_id:
            errors.append(f"duplicate slice_id {slice_id!r}")
        if not isinstance(goal, str) or not goal.strip():
            errors.append(f"empty language_goal for {slice_id!r}")
        elif not goal.strip().endswith("."):
            errors.append(f"language_goal for {slice_id!r} must end with a period")
        elif leakage_pattern.search(goal):
            errors.append(f"manuality leakage in language_goal for {slice_id!r}")
        by_id[slice_id] = goal.strip() if isinstance(goal, str) else goal
    if set(by_id) != set(expected_ids):
        errors.append("goal slice IDs do not exactly match the requested IDs")
    return errors


def _generate_slice_goals(
    slices,
    actions,
    writer_engine,
    reasoning_effort,
    max_attempts,
    batch_size=20,
):
    goals = {}
    pending = [item for item in slices if not item["is_terminal"]]
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        payload = []
        for item in batch:
            payload.append(
                {
                    "slice_id": item["slice_id"],
                    "actions": [
                        _goal_action_view(action)
                        for action in actions[item["start"]:item["end"]]
                    ],
                }
            )
        expected_ids = [item["slice_id"] for item in batch]
        result, _ = _model_json_call(
            TYPED_SLICE_GOAL_PROMPT,
            {"slices": json.dumps(payload, indent=2)},
            lambda candidate: validate_goal_batch(expected_ids, candidate),
            f"slice goal batch {offset // batch_size}",
            writer_engine,
            reasoning_effort,
            max_attempts,
        )
        goals.update(
            {item["slice_id"]: item["language_goal"] for item in result["goals"]}
        )
    return goals


def _catalog_entry_for_action(catalog, action):
    matches = [entry for entry in catalog if _action_triple(entry) == _action_triple(action)]
    if len(matches) != 1:
        raise TypedTrajectoryError(
            f"Expected exactly one canonical catalog match for {action['action_name']!r}; "
            f"found {len(matches)}"
        )
    return matches[0]


def _variant_key(variant):
    return (variant.get("manuality"), variant.get("bimanual_type"))


def _build_both_hands_catalog(catalog, target_sources):
    removal_by_triple = {}
    for source in target_sources:
        if not _is_uncoordinated_wrapper(source):
            continue
        parent = source["bimanual_action_definition"]
        removal_by_triple.setdefault(_action_triple(parent), set()).add(
            ("bimanual", "uncoordinated")
        )
    output = []
    for entry in catalog:
        copied = copy.deepcopy(entry)
        removals = removal_by_triple.get(_action_triple(entry), set())
        copied["execution_variants"] = [
            variant
            for variant in copied.get("execution_variants", [])
            if _variant_key(variant) not in removals
        ]
        if copied["execution_variants"]:
            output.append(copied)
    return output


def _build_one_hand_catalog(catalog):
    output = []
    for entry in catalog:
        variants = [
            copy.deepcopy(variant)
            for variant in entry.get("execution_variants", [])
            if variant.get("manuality") == "unimanual"
        ]
        if variants:
            copied = copy.deepcopy(entry)
            copied["execution_variants"] = variants
            output.append(copied)
    return output


def _catalog_has_variant(catalog, action, manuality, bimanual_type=None):
    matches = [entry for entry in catalog if _action_triple(entry) == _action_triple(action)]
    for entry in matches:
        for variant in entry.get("execution_variants", []):
            if variant.get("manuality") != manuality:
                continue
            if manuality == "bimanual" and variant.get("bimanual_type") != bimanual_type:
                continue
            return True
    return False


def validate_action_catalog(catalog, mode, target_sources):
    errors = []
    if not isinstance(catalog, list):
        return ["action catalog must be a list"]
    for index, entry in enumerate(catalog):
        if not isinstance(entry, dict) or not isinstance(entry.get("execution_variants"), list):
            errors.append(f"catalog[{index}] has invalid schema")
            continue
        if not entry["execution_variants"]:
            errors.append(f"catalog[{index}] has no execution variants")
        if mode == "one_hand" and any(
            variant.get("manuality") != "unimanual"
            for variant in entry["execution_variants"]
        ):
            errors.append(f"catalog[{index}] leaks a bimanual variant")
    for source in target_sources:
        if not _is_uncoordinated_wrapper(source):
            continue
        parent = source["bimanual_action_definition"]
        nested = source["sequential_unimanual_action_definitions"]
        if mode == "both_hands" and _catalog_has_variant(
            catalog, parent, "bimanual", "uncoordinated"
        ):
            errors.append(f"target parent leaked into both-hands catalog: {parent['action_name']}")
        for action in nested:
            if not _catalog_has_variant(catalog, action, "unimanual"):
                errors.append(f"nested component absent from catalog: {action['action_name']}")
    return errors


def _reconstruct_uncoordinated_midpoint(
    video_name,
    action_index,
    source,
    state_before,
    state_after,
    predicate_catalog,
    fluent_universe,
    writer_engine,
    reasoning_effort,
    max_attempts,
):
    nested = source["sequential_unimanual_action_definitions"]
    first = _planning_action(nested[0])
    second = _planning_action(nested[1])
    required = _dedupe(first["effect"] + second["precondition"])
    forward_result, forward_audit = _run_forward_repair(
        state_before,
        required,
        writer_engine,
        reasoning_effort,
        max_attempts,
        f"{video_name} action {action_index} synthetic midpoint forward",
    )
    backward_result, backward_audit = _run_backward_refinement(
        forward_result["state_new"],
        state_after,
        second,
        predicate_catalog,
        writer_engine,
        reasoning_effort,
        max_attempts,
        f"{video_name} action {action_index} synthetic midpoint backward",
        fluent_universe,
    )
    midpoint = backward_result["state_previous_refined"]
    errors = []
    if not set(first["precondition"]).issubset(state_before):
        errors.append("first nested action preconditions are absent from parent pre-state")
    if not set(first["effect"]).issubset(midpoint):
        errors.append("first nested action effects are absent from midpoint")
    if not set(second["precondition"]).issubset(midpoint):
        errors.append("second nested action preconditions are absent from midpoint")
    if not set(second["effect"]).issubset(state_after):
        errors.append("second nested action effects are absent from parent post-state")
    parent = source["bimanual_action_definition"]
    if not set(parent["effect"]).issubset(state_after):
        errors.append("parent effects are absent from parent post-state")
    if not all(_literal_allowed(predicate, predicate_catalog) for predicate in midpoint):
        errors.append("midpoint contains unknown predicates")
    if _state_contradictions(midpoint):
        errors.append("midpoint contains an explicit contradiction")
    errors.extend(_validate_total_state(midpoint, fluent_universe, "synthetic midpoint"))
    if errors:
        raise TypedTrajectoryError(
            f"{video_name} action {action_index} midpoint audit failed: "
            + "; ".join(errors)
        )
    return {
        "state": midpoint,
        "first_action": first,
        "second_action": second,
        "source_hands": [nested[0]["source_hand"], nested[1]["source_hand"]],
        "forward_audit": {**forward_result, **forward_audit, "required": required},
        "backward_audit": {**backward_result, **backward_audit},
    }


def _slice_specs(action_count):
    specs = []
    for start in range(action_count):
        for end in range(start + 1, action_count + 1):
            specs.append(
                {
                    "slice_id": f"S{start:03d}_{end:03d}",
                    "start": start,
                    "end": end,
                    "is_terminal": end == action_count,
                }
            )
    specs.append(
        {
            "slice_id": f"S{action_count:03d}_{action_count:03d}",
            "start": action_count,
            "end": action_count,
            "is_terminal": True,
        }
    )
    return specs


def _contains_coordinated(source_slice):
    return any(
        not _is_uncoordinated_wrapper(source)
        and source.get("manuality") == "bimanual"
        and source.get("bimanual_type") == "coordinated"
        for source in source_slice
    )


def _build_state_action_sequence(
    trajectory,
    start,
    end,
    mode,
    midpoint_cache,
):
    sequence = []
    expansions = []
    for action_index in range(start, end):
        source = trajectory["typed_action_sources"][action_index]
        state_before = trajectory["states"][action_index]
        if mode == "one_hand" and _is_uncoordinated_wrapper(source):
            midpoint = midpoint_cache[action_index]
            sequence.append(
                {"state": copy.deepcopy(state_before), "action": midpoint["first_action"]}
            )
            sequence.append(
                {"state": copy.deepcopy(midpoint["state"]), "action": midpoint["second_action"]}
            )
            expansions.append(
                {
                    "top_level_action_index": action_index,
                    "parent_action": copy.deepcopy(source["bimanual_action_definition"]),
                    "sequential_action_names": [
                        midpoint["first_action"]["action_name"],
                        midpoint["second_action"]["action_name"],
                    ],
                    "source_hands": midpoint["source_hands"],
                    "synthetic_midpoint_state": copy.deepcopy(midpoint["state"]),
                }
            )
        else:
            sequence.append(
                {
                    "state": copy.deepcopy(state_before),
                    "action": copy.deepcopy(trajectory["actions"][action_index]),
                }
            )
    sequence.append(
        {
            "state": copy.deepcopy(trajectory["states"][end]),
            "action": copy.deepcopy(GOAL_ACTION),
        }
    )
    return sequence, expansions


def validate_training_example(
    sequence,
    mode,
    source_slice,
    action_catalog,
    predicate_catalog,
    fluent_universe,
    base_goal,
    full_goal,
):
    errors = []
    if not isinstance(sequence, list) or not sequence:
        return ["state-action sequence must be non-empty"]
    if sequence[-1].get("action") != GOAL_ACTION:
        errors.append("state-action sequence must terminate with goal is achieved")
    target_actions = [item.get("action") for item in sequence[:-1]]
    for index, item in enumerate(sequence):
        if not isinstance(item, dict) or set(item) != {"state", "action"}:
            errors.append(f"sequence[{index}] has invalid schema")
            continue
        state = item["state"]
        if not isinstance(state, list) or not all(
            _literal_allowed(predicate, predicate_catalog) for predicate in state
        ):
            errors.append(f"sequence[{index}] has invalid state vocabulary")
            continue
        if _state_contradictions(state):
            errors.append(f"sequence[{index}] state contains contradiction")
        errors.extend(
            _validate_total_state(
                state,
                fluent_universe,
                f"sequence[{index}] state",
            )
        )
        action = item["action"]
        if action != GOAL_ACTION:
            errors.extend(_validate_definition(action, f"sequence[{index}].action"))
            if not set(action["precondition"]).issubset(state):
                errors.append(f"sequence[{index}] action preconditions are not satisfied")
            if index + 1 < len(sequence) and not set(action["effect"]).issubset(
                sequence[index + 1]["state"]
            ):
                errors.append(f"sequence[{index}] action effects are not in next state")
    if mode == "one_hand":
        if any(
            not isinstance(action, dict) or action.get("manuality") != "unimanual"
            for action in target_actions
        ):
            errors.append("one-hand target contains a bimanual action")
        parent_triples = {
            _action_triple(source["bimanual_action_definition"])
            for source in source_slice
            if _is_uncoordinated_wrapper(source)
        }
        if any(_action_triple(action) in parent_triples for action in target_actions):
            errors.append("one-hand target contains an uncoordinated parent")
    else:
        expected = [_top_level_definition(source) for source in source_slice]
        if target_actions != expected:
            errors.append("both-hands target does not preserve the real top-level sequence")
    errors.extend(validate_action_catalog(action_catalog, mode, source_slice))
    if not isinstance(base_goal, str) or not base_goal.strip():
        errors.append("base goal is empty")
    else:
        expected_suffix = (
            "You can use both hands."
            if mode == "both_hands"
            else "You can only use one hand."
        )
        if full_goal != f"{base_goal.rstrip()} {expected_suffix}":
            errors.append("full goal does not equal shared base goal plus capability sentence")
    return errors


def _write_training_example(
    example_dir,
    complete_video_dir,
    trajectory,
    spec,
    mode,
    sequence,
    expansions,
    action_catalog,
    base_goal,
):
    start = spec["start"]
    source_slice = trajectory["typed_action_sources"][start:spec["end"]]
    capability = (
        "You can use both hands." if mode == "both_hands" else "You can only use one hand."
    )
    full_goal = f"{base_goal.rstrip()} {capability}"
    example_dir = Path(example_dir)
    example_dir.mkdir(parents=True, exist_ok=True)
    source_step_dir = Path(complete_video_dir) / f"plan_step_{start:03d}"
    shutil.copy2(
        source_step_dir / "img_current_observation.png",
        example_dir / "img_current_observation.png",
    )
    _json_dump(example_dir / "belief_state.json", trajectory["states"][start])
    _json_dump(example_dir / "action_history.json", trajectory["actions"][:start])
    _json_dump(example_dir / "goal_from_action_sequence.json", {"language_goal": full_goal})
    _json_dump(example_dir / "state_action_sequence.json", sequence)
    _json_dump(example_dir / "action_catalog.json", action_catalog)
    _json_dump(
        example_dir / "trajectory_variant.json",
        {
            "video_name": trajectory["video_name"],
            "slice_id": spec["slice_id"],
            "slice_start": spec["start"],
            "slice_end": spec["end"],
            "ability_mode": mode,
            "base_goal": base_goal,
            "capability_sentence": capability,
            "real_top_level_action_count": len(source_slice),
            "target_action_count": len(sequence) - 1,
            "source_representation": "real_top_level",
            "target_representation": (
                "all_uncoordinated_parents_expanded"
                if mode == "one_hand"
                else "real_top_level"
            ),
            "expansions": expansions,
        },
    )


def _expected_subsequence_manifest(
    complete_dir,
    data_dir,
    segmentation_version_name,
    operator_version_name,
    video_names,
    task_goal,
    writer_engine,
    reasoning_effort,
    max_attempts,
    complete_manifest_hash,
):
    return {
        "version": TYPED_SUBSEQUENCE_VERSION,
        "complete_state_action_sequences_dir": os.path.abspath(complete_dir),
        "data_dir": os.path.abspath(data_dir),
        "segmentation_version_name": segmentation_version_name,
        "operator_version_name": operator_version_name,
        "video_names": sorted(video_names),
        "task_goal": task_goal,
        "writer_engine": writer_engine,
        "reasoning_effort": reasoning_effort,
        "max_attempts": max_attempts,
        "prompt_hash": _prompt_hash(),
        "complete_manifest_fingerprint": complete_manifest_hash,
    }


def _validate_subsequence_output(
    output_dir,
    expected_manifest,
    complete_state_action_sequences_dir=None,
    action_catalog=None,
    predicate_catalog=None,
):
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        return ["missing subsequence manifest"]
    manifest = _json_load(manifest_path)
    for key, value in expected_manifest.items():
        if manifest.get(key) != value:
            return [f"subsequence manifest mismatch for {key}"]
    required_files = {
        "belief_state.json",
        "action_history.json",
        "img_current_observation.png",
        "goal_from_action_sequence.json",
        "state_action_sequence.json",
        "action_catalog.json",
        "trajectory_variant.json",
    }
    expected_examples = manifest.get("expected_example_directories")
    if not isinstance(expected_examples, dict):
        return ["subsequence manifest lacks expected example directory lists"]
    errors = []
    discovered_total = 0
    paired_base_goals = {}
    for video_name, names in expected_examples.items():
        if not isinstance(names, list):
            errors.append(f"{video_name} expected example list is invalid")
            continue
        actual_names = sorted(
            path.name for path in (output_dir / video_name).iterdir() if path.is_dir()
        ) if (output_dir / video_name).exists() else []
        if actual_names != sorted(names):
            errors.append(f"{video_name} example directory set mismatch")
            continue
        discovered_total += len(names)
        for name in names:
            example_dir = output_dir / video_name / name
            missing = [filename for filename in required_files if not (example_dir / filename).exists()]
            if missing:
                errors.append(f"{video_name}/{name} missing {missing}")
                continue
            if (
                complete_state_action_sequences_dir is None
                or action_catalog is None
                or predicate_catalog is None
            ):
                continue
            trajectory_path = (
                Path(complete_state_action_sequences_dir) / video_name / "trajectory.json"
            )
            if not trajectory_path.exists():
                errors.append(f"{video_name}/{name} complete trajectory is missing")
                continue
            trajectory = _json_load(trajectory_path)
            variant = _json_load(example_dir / "trajectory_variant.json")
            start = variant.get("slice_start")
            end = variant.get("slice_end")
            mode = variant.get("ability_mode")
            if (
                not isinstance(start, int)
                or not isinstance(end, int)
                or not (0 <= start <= end <= len(trajectory["actions"]))
            ):
                errors.append(f"{video_name}/{name} has invalid slice bounds")
                continue
            if mode not in {"both_hands", "one_hand"}:
                errors.append(f"{video_name}/{name} has invalid ability mode")
                continue
            expected_name = (
                f"plan_step_{start:03d}_to_plan_step_{end:03d}__{mode}"
            )
            if name != expected_name:
                errors.append(f"{video_name}/{name} directory name disagrees with metadata")
            source_slice = trajectory["typed_action_sources"][start:end]
            if mode == "one_hand" and _contains_coordinated(source_slice):
                errors.append(f"{video_name}/{name} is an illegal coordinated one-hand slice")
            sequence = _json_load(example_dir / "state_action_sequence.json")
            catalog = _json_load(example_dir / "action_catalog.json")
            goal_record = _json_load(example_dir / "goal_from_action_sequence.json")
            base_goal = variant.get("base_goal")
            full_goal = goal_record.get("language_goal") if isinstance(goal_record, dict) else None
            errors.extend(
                f"{video_name}/{name}: {error}"
                for error in validate_training_example(
                    sequence,
                    mode,
                    source_slice,
                    catalog,
                    predicate_catalog,
                    trajectory["state_fluent_universe"],
                    base_goal,
                    full_goal,
                )
            )
            expected_catalog = (
                _build_both_hands_catalog(action_catalog, source_slice)
                if mode == "both_hands"
                else _build_one_hand_catalog(action_catalog)
            )
            if catalog != expected_catalog:
                errors.append(f"{video_name}/{name} action catalog was mutated")
            if _json_load(example_dir / "belief_state.json") != trajectory["states"][start]:
                errors.append(f"{video_name}/{name} belief state is stale")
            if _json_load(example_dir / "action_history.json") != trajectory["actions"][:start]:
                errors.append(f"{video_name}/{name} action history is stale")
            pair_key = (video_name, start, end)
            previous_base = paired_base_goals.setdefault(pair_key, base_goal)
            if previous_base != base_goal:
                errors.append(f"{video_name}/{name} does not share its paired base goal")
    if manifest.get("total_example_count") != discovered_total:
        errors.append("subsequence total example count mismatch")
    return errors


def _generate_subsequence_video(
    *,
    video_name,
    trajectory,
    task_goal,
    stage_dir,
    complete_state_action_sequences_dir,
    catalog,
    predicate_catalog,
    writer_engine,
    reasoning_effort,
    max_attempts,
    goal_batch_size,
):
    specs = _slice_specs(len(trajectory["actions"]))
    goals = {
        spec["slice_id"]: task_goal
        for spec in specs
        if spec["is_terminal"]
    }
    goals.update(
        _generate_slice_goals(
            specs,
            trajectory["actions"],
            writer_engine,
            reasoning_effort,
            max_attempts,
            goal_batch_size,
        )
    )
    midpoint_cache = {}
    for action_index, source in enumerate(trajectory["typed_action_sources"]):
        if _is_uncoordinated_wrapper(source):
            midpoint_cache[action_index] = _reconstruct_uncoordinated_midpoint(
                video_name,
                action_index,
                source,
                trajectory["states"][action_index],
                trajectory["states"][action_index + 1],
                predicate_catalog,
                trajectory["state_fluent_universe"],
                writer_engine,
                reasoning_effort,
                max_attempts,
            )

    video_stage = Path(stage_dir) / video_name
    shutil.rmtree(video_stage, ignore_errors=True)
    video_stage.mkdir(parents=True, exist_ok=True)
    names = []
    both_count = 0
    one_count = 0
    expanded_one_count = 0
    for spec in specs:
        source_slice = trajectory["typed_action_sources"][spec["start"]:spec["end"]]
        base_goal = goals[spec["slice_id"]]
        sequence, expansions = _build_state_action_sequence(
            trajectory,
            spec["start"],
            spec["end"],
            "both_hands",
            midpoint_cache,
        )
        both_catalog = _build_both_hands_catalog(catalog, source_slice)
        full_goal = f"{base_goal.rstrip()} You can use both hands."
        errors = validate_training_example(
            sequence,
            "both_hands",
            source_slice,
            both_catalog,
            predicate_catalog,
            trajectory["state_fluent_universe"],
            base_goal,
            full_goal,
        )
        if errors:
            raise TypedTrajectoryError(
                f"{video_name} {spec['slice_id']} both-hands audit failed: "
                + "; ".join(errors)
            )
        name = (
            f"plan_step_{spec['start']:03d}_to_plan_step_{spec['end']:03d}"
            "__both_hands"
        )
        _write_training_example(
            video_stage / name,
            Path(complete_state_action_sequences_dir) / video_name,
            trajectory,
            spec,
            "both_hands",
            sequence,
            expansions,
            both_catalog,
            base_goal,
        )
        names.append(name)
        both_count += 1

        if not _contains_coordinated(source_slice):
            sequence, expansions = _build_state_action_sequence(
                trajectory,
                spec["start"],
                spec["end"],
                "one_hand",
                midpoint_cache,
            )
            one_catalog = _build_one_hand_catalog(catalog)
            full_goal = f"{base_goal.rstrip()} You can only use one hand."
            errors = validate_training_example(
                sequence,
                "one_hand",
                source_slice,
                one_catalog,
                predicate_catalog,
                trajectory["state_fluent_universe"],
                base_goal,
                full_goal,
            )
            if errors:
                raise TypedTrajectoryError(
                    f"{video_name} {spec['slice_id']} one-hand audit failed: "
                    + "; ".join(errors)
                )
            name = (
                f"plan_step_{spec['start']:03d}_to_plan_step_{spec['end']:03d}"
                "__one_hand"
            )
            _write_training_example(
                video_stage / name,
                Path(complete_state_action_sequences_dir) / video_name,
                trajectory,
                spec,
                "one_hand",
                sequence,
                expansions,
                one_catalog,
                base_goal,
            )
            names.append(name)
            one_count += 1
            if expansions:
                expanded_one_count += 1

    _json_dump(
        video_stage / "synthetic_midpoints.json",
        {str(index): value for index, value in sorted(midpoint_cache.items())},
    )
    summary = {
        "action_count": len(trajectory["actions"]),
        "nonempty_slice_count": len(specs) - 1,
        "terminal_zero_action_slice_count": 1,
        "both_hands_example_count": both_count,
        "one_hand_example_count": one_count,
        "expanded_one_hand_example_count": expanded_one_count,
        "total_example_count": both_count + one_count,
        "synthetic_midpoint_count": len(midpoint_cache),
    }
    return sorted(names), summary


def generate_typed_bimanual_all_sub_state_action_sequences(
    *,
    complete_state_action_sequences_dir,
    all_sub_state_action_sequences_dir,
    data_dir,
    segmentation_version_name,
    operator_version_name,
    task_goal,
    video_names=None,
    writer_engine=DEFAULT_GPT_ENGINE,
    reasoning_effort=DEFAULT_GPT_REASONING_EFFORT,
    max_attempts=20,
    goal_batch_size=20,
    max_concurrency=1,
):
    """Generate both-hands and eligible one-hand contiguous training slices."""
    max_concurrency = _validated_max_concurrency(max_concurrency)
    if not isinstance(task_goal, str) or not task_goal.strip():
        raise TypedTrajectoryError("task_goal must be a non-empty string")
    if not task_goal.strip().endswith("."):
        task_goal = task_goal.strip() + "."
    artifacts, records = _load_validated_inputs(
        data_dir,
        segmentation_version_name,
        operator_version_name,
        video_names,
    )
    complete_manifest_path = Path(complete_state_action_sequences_dir) / "manifest.json"
    if not complete_manifest_path.exists():
        raise TypedTrajectoryError("Complete trajectory manifest does not exist")
    complete_manifest = _json_load(complete_manifest_path)
    complete_expected = _expected_complete_manifest(
        data_dir,
        segmentation_version_name,
        operator_version_name,
        records,
        complete_manifest.get("fps"),
        complete_manifest.get("writer_engine"),
        complete_manifest.get("reasoning_effort"),
        complete_manifest.get("max_attempts"),
        _input_fingerprints(
            data_dir,
            segmentation_version_name,
            operator_version_name,
            records,
        ),
    )
    complete_errors = _validate_complete_output(
        complete_state_action_sequences_dir,
        complete_expected,
        records,
        artifacts["predicate_catalog"],
    )
    if complete_errors:
        raise TypedTrajectoryError(
            "Complete trajectory input failed audit: " + "; ".join(complete_errors[:10])
        )
    expected_manifest = _expected_subsequence_manifest(
        complete_state_action_sequences_dir,
        data_dir,
        segmentation_version_name,
        operator_version_name,
        records,
        task_goal,
        writer_engine,
        reasoning_effort,
        max_attempts,
        _sha256_file(complete_manifest_path),
    )
    if os.path.exists(all_sub_state_action_sequences_dir):
        errors = _validate_subsequence_output(
            all_sub_state_action_sequences_dir,
            expected_manifest,
            complete_state_action_sequences_dir,
            artifacts["typed_catalog"],
            artifacts["predicate_catalog"],
        )
        if not errors:
            print(
                "Validated typed sub-trajectory output; skipping: "
                + all_sub_state_action_sequences_dir
            )
            return all_sub_state_action_sequences_dir
        print("Existing sub-trajectory output is stale or invalid: " + "; ".join(errors[:5]))

    stage_dir = str(
        Path(all_sub_state_action_sequences_dir).with_name(
            Path(all_sub_state_action_sequences_dir).name + ".staging"
        )
    )
    checkpoint_path = Path(stage_dir) / "checkpoint_manifest.json"
    if Path(stage_dir).exists():
        checkpoint = _json_load(checkpoint_path) if checkpoint_path.exists() else None
        if not isinstance(checkpoint, dict) or checkpoint.get("expected") != expected_manifest:
            shutil.rmtree(stage_dir)
    Path(stage_dir).mkdir(parents=True, exist_ok=True)
    checkpoint = (
        _json_load(checkpoint_path)
        if checkpoint_path.exists()
        else {"expected": expected_manifest, "completed_videos": []}
    )
    completed = set(checkpoint.get("completed_videos", []))
    expected_directories = {}
    video_summaries = {}
    catalog = artifacts["typed_catalog"]
    predicate_catalog = artifacts["predicate_catalog"]

    partial_manifest_path = Path(stage_dir) / "manifest.json"
    pending = []
    partial_manifest = (
        _json_load(partial_manifest_path)
        if partial_manifest_path.exists()
        else None
    )
    resumable = False
    if completed and isinstance(partial_manifest, dict):
        resumable = not _validate_subsequence_output(
            stage_dir,
            expected_manifest,
            complete_state_action_sequences_dir,
            catalog,
            predicate_catalog,
        )
    if resumable:
        stored_directories = partial_manifest.get("expected_example_directories", {})
        stored_summaries = partial_manifest.get("videos", {})
        for video_name in sorted(completed):
            if video_name in stored_directories and video_name in stored_summaries:
                expected_directories[video_name] = stored_directories[video_name]
                video_summaries[video_name] = stored_summaries[video_name]
                print(f"Resuming validated completed subsequences for {video_name}")
            else:
                completed.remove(video_name)
    elif completed:
        for video_name in list(completed):
            shutil.rmtree(Path(stage_dir) / video_name, ignore_errors=True)
        completed.clear()

    for video_name in sorted(records):
        if video_name not in completed:
            trajectory = _json_load(
                Path(complete_state_action_sequences_dir)
                / video_name
                / "trajectory.json"
            )
            pending.append((video_name, trajectory))

    def generate_video(video_name, trajectory):
        names, summary = _generate_subsequence_video(
            video_name=video_name,
            trajectory=trajectory,
            task_goal=task_goal,
            stage_dir=stage_dir,
            complete_state_action_sequences_dir=complete_state_action_sequences_dir,
            catalog=catalog,
            predicate_catalog=predicate_catalog,
            writer_engine=writer_engine,
            reasoning_effort=reasoning_effort,
            max_attempts=max_attempts,
            goal_batch_size=goal_batch_size,
        )
        return video_name, names, summary

    with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
        futures = {
            executor.submit(generate_video, video_name, trajectory): video_name
            for video_name, trajectory in pending
        }
        for future in as_completed(futures):
            video_name, names, summary = future.result()
            expected_directories[video_name] = names
            video_summaries[video_name] = summary
            completed.add(video_name)
            checkpoint["completed_videos"] = sorted(completed)
            _json_dump(checkpoint_path, checkpoint)
            partial_manifest = {
                **expected_manifest,
                "generation_max_concurrency": max_concurrency,
                "videos": copy.deepcopy(dict(sorted(video_summaries.items()))),
                "expected_example_directories": copy.deepcopy(
                    dict(sorted(expected_directories.items()))
                ),
                "total_example_count": sum(
                    item["total_example_count"]
                    for item in video_summaries.values()
                ),
                "partial": True,
            }
            _json_dump(partial_manifest_path, partial_manifest)
            print(f"Completed validated subsequences for {video_name}")

    video_summaries = dict(sorted(video_summaries.items()))
    expected_directories = dict(sorted(expected_directories.items()))
    manifest = {
        **expected_manifest,
        "generation_max_concurrency": max_concurrency,
        "videos": video_summaries,
        "expected_example_directories": expected_directories,
        "total_example_count": sum(
            summary["total_example_count"] for summary in video_summaries.values()
        ),
    }
    _json_dump(Path(stage_dir) / "manifest.json", manifest)
    checkpoint_path.unlink(missing_ok=True)
    errors = _validate_subsequence_output(
        stage_dir,
        expected_manifest,
        complete_state_action_sequences_dir,
        catalog,
        predicate_catalog,
    )
    if errors:
        raise TypedTrajectoryError(
            "Sub-trajectory output failed final audit: " + "; ".join(errors[:10])
        )
    _atomic_commit_directory(stage_dir, all_sub_state_action_sequences_dir)
    print(f"Saved typed planner fine-tuning examples to {all_sub_state_action_sequences_dir}")
    return all_sub_state_action_sequences_dir


def generate_typed_bimanual_planner_finetuning_data(
    *,
    data_dir,
    segmentation_version_name,
    operator_version_name,
    output_dir,
    task_goal,
    video_names=None,
    new_fps=20,
    writer_engine=DEFAULT_GPT_ENGINE,
    reasoning_effort=DEFAULT_GPT_REASONING_EFFORT,
    max_attempts=20,
    goal_batch_size=20,
    max_concurrency=1,
):
    """Run complete reconstruction followed by typed sub-trajectory generation."""
    complete_dir = os.path.join(output_dir, "complete")
    sub_dir = os.path.join(output_dir, "sub_sequences")
    generate_typed_bimanual_complete_state_action_sequences(
        data_dir=data_dir,
        segmentation_version_name=segmentation_version_name,
        operator_version_name=operator_version_name,
        output_dir=complete_dir,
        video_names=video_names,
        new_fps=new_fps,
        writer_engine=writer_engine,
        reasoning_effort=reasoning_effort,
        max_attempts=max_attempts,
        max_concurrency=max_concurrency,
    )
    generate_typed_bimanual_all_sub_state_action_sequences(
        complete_state_action_sequences_dir=complete_dir,
        all_sub_state_action_sequences_dir=sub_dir,
        data_dir=data_dir,
        segmentation_version_name=segmentation_version_name,
        operator_version_name=operator_version_name,
        task_goal=task_goal,
        video_names=video_names,
        writer_engine=writer_engine,
        reasoning_effort=reasoning_effort,
        max_attempts=max_attempts,
        goal_batch_size=goal_batch_size,
        max_concurrency=max_concurrency,
    )
    return {"complete": complete_dir, "sub_sequences": sub_dir}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate planner supervision for a task domain.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--segmentation-version-name", required=True)
    parser.add_argument("--operator-version-name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task-goal", required=True)
    generate_typed_bimanual_planner_finetuning_data(**vars(parser.parse_args()))
