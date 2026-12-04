"""
FastAPI frontend-backend integration server for the PAW online planning system.

This server wraps PlanningBackend with a mobile-first web UI and a small JSON API.
It is intentionally single-session/single-task-at-a-time because PlanningBackend
keeps in-memory planner state.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from omegaconf import OmegaConf
from PIL import Image

from paw.foundation_model.gpt import multimodal_query
from online_planning import PlanningBackend


APP_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = APP_DIR / "web_frontend"

app = FastAPI(title="PAW Integrated Planning System")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

BACKEND: Optional[PlanningBackend] = None
APP_CONFIG: Dict[str, Any] = {}
BACKEND_LOCK = asyncio.Lock()
REPHRASE_CACHE: Dict[str, str] = {}
USER_TASK_STARTED = False


def _str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    value_str = str(value).strip().lower()
    if value_str in {"true", "1", "yes", "y", "t"}:
        return True
    if value_str in {"false", "0", "no", "n", "f"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def _default_config() -> Dict[str, Any]:
    return {
        "backend": {
            "task_domain_name": "boil_water",
            "base_cfg_path": "configs/base.yaml",
            "predictor_cfg_path": None,
            "sft_predictor_checkpoint_path": None,
            "planner_cfg_path": "configs/boil_water/online_planning/planner/qwen3vl_8b_instruct_bnb_4b.yaml",
            "sft_planner_checkpoint_path": None,
            "output_dir": "paw_data/boil_water/experiments/integrated_online_planning",
            "data_dir": "paw_data/boil_water/collection_c",
            "operator_version_name": "operators_gpt4o",
            "planner_type": None,
            "is_baseline": False,
            "use_action_history": True,
            "planner_world_model": False,
            "goal_from_action_sequence": False,
            "goal_from_state_summary": True,
            "language_goal": None,
        },
        "server": {
            "host": "0.0.0.0",
            "port": 8000,
            "rephrase_engine": "gpt-4o",
        },
    }


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _as_plain_dict(config: Any) -> Dict[str, Any]:
    return OmegaConf.to_container(config, resolve=True) if config is not None else {}


def _none_if_empty(value: Optional[str]) -> Optional[str]:
    if value in [None, ""]:
        return None
    return value


def _assert_local_path(path_value: Optional[str], *, name: str, required: bool = True):
    path_value = _none_if_empty(path_value)
    if path_value is None:
        if required:
            raise ValueError(f"{name} is required and must be a local EC2 path.")
        return None
    if str(path_value).startswith("s3://"):
        raise ValueError(f"{name} must be a local EC2 path, got S3 URI: {path_value}")
    if not os.path.exists(path_value):
        raise FileNotFoundError(f"{name} does not exist: {path_value}")
    return path_value


def _validate_local_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    backend_cfg = cfg["backend"]
    is_baseline = _str2bool(backend_cfg.get("is_baseline", False))
    backend_cfg["base_cfg_path"] = _assert_local_path(
        backend_cfg.get("base_cfg_path"), name="base_cfg_path"
    )
    backend_cfg["planner_cfg_path"] = _assert_local_path(
        backend_cfg.get("planner_cfg_path"), name="planner_cfg_path"
    )
    backend_cfg["data_dir"] = _assert_local_path(
        backend_cfg.get("data_dir"), name="data_dir"
    )
    backend_cfg["predictor_cfg_path"] = _assert_local_path(
        backend_cfg.get("predictor_cfg_path"),
        name="predictor_cfg_path",
        required=(not is_baseline),
    )
    backend_cfg["sft_predictor_checkpoint_path"] = _assert_local_path(
        backend_cfg.get("sft_predictor_checkpoint_path"),
        name="sft_predictor_checkpoint_path",
        required=False,
    )
    backend_cfg["sft_planner_checkpoint_path"] = _assert_local_path(
        backend_cfg.get("sft_planner_checkpoint_path"),
        name="sft_planner_checkpoint_path",
        required=False,
    )
    operator_dir = os.path.join(
        backend_cfg["data_dir"], backend_cfg.get("operator_version_name", "")
    )
    _assert_local_path(operator_dir, name="operator directory")

    output_dir = backend_cfg.get("output_dir")
    if _none_if_empty(output_dir) is None:
        raise ValueError("output_dir is required and must be a local writable path.")
    if str(output_dir).startswith("s3://"):
        raise ValueError(f"output_dir must be a local writable path, got S3 URI: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    return cfg


def build_config_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = _default_config()
    if args.config_yaml:
        yaml_cfg = _as_plain_dict(OmegaConf.load(args.config_yaml))
        _deep_update(cfg, yaml_cfg)

    cli_updates: Dict[str, Dict[str, Any]] = {"backend": {}, "server": {}}
    for key in [
        "task_domain_name",
        "base_cfg_path",
        "predictor_cfg_path",
        "sft_predictor_checkpoint_path",
        "planner_cfg_path",
        "sft_planner_checkpoint_path",
        "output_dir",
        "data_dir",
        "operator_version_name",
        "planner_type",
        "language_goal",
    ]:
        value = getattr(args, key)
        if value is not None:
            cli_updates["backend"][key] = value

    for key in [
        "is_baseline",
        "use_action_history",
        "planner_world_model",
        "goal_from_action_sequence",
        "goal_from_state_summary",
    ]:
        value = getattr(args, key)
        if value is not None:
            cli_updates["backend"][key] = value

    for key in ["host", "port", "rephrase_engine"]:
        value = getattr(args, key)
        if value is not None:
            cli_updates["server"][key] = value

    _deep_update(cfg, cli_updates)
    return _validate_local_paths(cfg)


def create_backend(cfg: Dict[str, Any]) -> PlanningBackend:
    backend_cfg = cfg["backend"]
    return PlanningBackend(**backend_cfg)


def _backend_required() -> PlanningBackend:
    if BACKEND is None:
        raise HTTPException(status_code=503, detail="Planning backend is not initialized.")
    return BACKEND


def _json_ok(payload: Dict[str, Any]) -> JSONResponse:
    return JSONResponse({"ok": True, **payload})


def _json_error(exc: Exception, status_code: int = 400) -> JSONResponse:
    return JSONResponse(
        {
            "ok": False,
            "error_type": exc.__class__.__name__,
            "message": str(exc),
        },
        status_code=status_code,
    )


async def _decode_upload_image(image: UploadFile) -> np.ndarray:
    image_bytes = await image.read()
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")

    with Image.open(io.BytesIO(image_bytes)) as pil_img:
        pil_img = pil_img.convert("RGB")
        return np.array(pil_img)


def _is_info_gathering_action(action_name: Optional[str]) -> bool:
    if not action_name:
        return False
    lowered = action_name.lower()
    return "inspect" in lowered or "check" in lowered


def _fallback_info_question(action_name: str) -> str:
    text = action_name.strip().lower()
    water_match = re.match(
        r"^(?:inspect|check)\s+(.+?)\s+for\s+water\s+and\s+find\b",
        text,
    )
    if water_match:
        return f"Does {water_match.group(1)} contain water?"

    empty_match = re.match(
        r"^(?:inspect|check)\s+(.+?)\s+for\s+emptiness\s+and\s+find\b",
        text,
    )
    if empty_match:
        return f"Is {empty_match.group(1)} empty?"

    return f"Please answer yes or no after checking: {action_name}"


def rephrase_info_action(action_name: str) -> Optional[str]:
    if not _is_info_gathering_action(action_name):
        return None
    if action_name in REPHRASE_CACHE:
        return REPHRASE_CACHE[action_name]

    prompt = f"""
You convert robotic information-gathering action names into concise yes/no questions
for a human user. Return only one natural-language question, no quotes, no bullets.

Examples:
Action: inspect the closed pot for water and find it contains water
Question: Does the closed pot contain water?

Action: inspect the closed pot for water and find it does not contain water
Question: Does the closed pot contain water?

Action: inspect the closed microwave for emptiness and find it is empty
Question: Is the closed microwave empty?

Action: {action_name}
Question:
""".strip()
    question = None
    try:
        engine = APP_CONFIG.get("server", {}).get("rephrase_engine", "gpt-4o")
        completions = multimodal_query(prompt, [], engine=engine)
        if completions and completions[0]:
            question = completions[0].strip().strip('"')
    except Exception as exc:
        print(f"[Rephrase] GPT rephrase failed: {exc}")

    if not question:
        question = _fallback_info_question(action_name)
    REPHRASE_CACHE[action_name] = question
    return question


def _public_action_payload(action: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not action:
        return {
            "action_name": None,
            "is_info_gathering": False,
            "info_question": None,
        }
    action_name = action.get("action_name", "")
    return {
        "action_name": action_name,
        "is_info_gathering": _is_info_gathering_action(action_name),
        "info_question": rephrase_info_action(action_name),
    }


def _belief_state_payload(backend: PlanningBackend) -> Optional[Dict[str, str]]:
    if backend.is_baseline:
        return None
    belief_state = getattr(backend.planner, "belief_state", {})
    return {key: belief_state[key] for key in sorted(belief_state)}


def _latest_belief_log_dir(backend: PlanningBackend) -> Optional[Path]:
    session_dir = Path(getattr(backend, "session_dir", ""))
    if not session_dir.exists():
        return None

    candidates = []
    for child in session_dir.iterdir():
        if not child.is_dir():
            continue
        match = re.fullmatch(r"plan_step_(\d+)", child.name)
        if match and (child / "belief_state.json").exists():
            candidates.append((int(match.group(1)), child))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: item[0])[-1][1]


def _sync_belief_state_logs(backend: PlanningBackend, predicate: str):
    log_dir = _latest_belief_log_dir(backend)
    if log_dir is None:
        return

    belief_state = getattr(backend.planner, "belief_state", {})
    belief_state_path = log_dir / "belief_state.json"
    with open(belief_state_path, "w") as f:
        json.dump({key: belief_state[key] for key in sorted(belief_state)}, f, indent=4)

    predicate_eval_path = log_dir / "predicate_evaluation.json"
    if predicate_eval_path.exists():
        try:
            with open(predicate_eval_path, "r") as f:
                predicate_eval = json.load(f)
        except Exception:
            predicate_eval = {}
        if predicate in predicate_eval:
            predicate_eval[predicate] = belief_state[predicate]
            with open(predicate_eval_path, "w") as f:
                json.dump(predicate_eval, f, indent=4)


def _action_history_payload(backend: PlanningBackend) -> list[Dict[str, Any]]:
    history_buffer = getattr(backend.planner, "history_buffer", None)
    if history_buffer is None:
        return []
    actions_high = getattr(history_buffer, "actions_high", [])
    payload = []
    for action_high in actions_high:
        action = getattr(action_high, "action", {}) or {}
        payload.append(
            {
                "step_index": getattr(action_high, "step_index", None),
                "action_name": action.get("action_name", ""),
            }
        )
    return payload


def _status_payload(backend: PlanningBackend) -> Dict[str, Any]:
    return {
        "planner_type": backend.planner_type,
        "is_baseline": backend.is_baseline,
        "use_action_history": backend.use_action_history,
        "planner_world_model": backend.planner_world_model,
        "state": getattr(backend, "_backend_state", None),
        "plan_index": getattr(backend.planner, "plan_index", None),
        "language_goal": backend.language_goal,
        "current_action": _public_action_payload(backend.last_proposed_action),
        "action_history": _action_history_payload(backend),
        "belief_state": _belief_state_payload(backend),
        "session_root_dir": getattr(backend, "session_root_dir", None),
        "session_dir": getattr(backend, "session_dir", None),
        "task_plan_index": getattr(backend, "task_plan_index", None),
    }


@app.on_event("startup")
async def startup_event():
    global BACKEND
    if not APP_CONFIG:
        print("[Startup] APP_CONFIG is empty. Use __main__ entrypoint or set config before startup.")
        return
    BACKEND = create_backend(APP_CONFIG)
    print("[Startup] Planning backend initialized.")


@app.get("/")
async def index():
    static_version = str(
        int(
            max(
                (FRONTEND_DIR / "app.js").stat().st_mtime,
                (FRONTEND_DIR / "styles.css").stat().st_mtime,
                (FRONTEND_DIR / "index.html").stat().st_mtime,
            )
        )
    )
    html = (FRONTEND_DIR / "index.html").read_text()
    return HTMLResponse(
        html.replace("{{STATIC_VERSION}}", static_version),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/api/status")
async def status():
    backend = _backend_required()
    return _json_ok({"status": _status_payload(backend)})


@app.post("/api/task/start")
async def start_task(language_goal: str = Form(...)):
    global USER_TASK_STARTED
    backend = _backend_required()
    try:
        async with BACKEND_LOCK:
            backend.reset(
                language_goal=language_goal,
                start_new_task_session=USER_TASK_STARTED,
            )
            USER_TASK_STARTED = True
            return _json_ok({"status": _status_payload(backend)})
    except Exception as exc:
        return _json_error(exc)


@app.post("/api/observe")
async def observe(
    image: UploadFile = File(...),
    info_ground_truth: Optional[str] = Form(None),
):
    backend = _backend_required()
    try:
        image_array = await _decode_upload_image(image)
        normalized_gt = info_ground_truth.strip().lower() if info_ground_truth else None
        if normalized_gt not in [None, "", "yes", "no"]:
            raise ValueError("info_ground_truth must be 'yes' or 'no' when provided.")
        normalized_gt = normalized_gt or None
        async with BACKEND_LOCK:
            recorded_action = backend.observe(image_array, info_ground_truth=normalized_gt)
            return _json_ok(
                {
                    "recorded_action_name": (
                        recorded_action.get("action_name") if recorded_action else None
                    ),
                    "status": _status_payload(backend),
                }
            )
    except Exception as exc:
        return _json_error(exc)


@app.post("/api/plan")
async def plan(language_goal: Optional[str] = Form(None)):
    backend = _backend_required()
    try:
        async with BACKEND_LOCK:
            action = backend.plan(language_goal=language_goal)
            return _json_ok({"action": _public_action_payload(action), "status": _status_payload(backend)})
    except Exception as exc:
        return _json_error(exc)


@app.post("/api/replan")
async def replan(
    image: UploadFile = File(...),
    intervention_msg: str = Form(...),
    language_goal: Optional[str] = Form(None),
):
    backend = _backend_required()
    try:
        image_array = await _decode_upload_image(image)
        async with BACKEND_LOCK:
            action = backend.intervention_replan(
                image_array,
                intervention_msg=intervention_msg,
                language_goal=language_goal,
            )
            return _json_ok({"action": _public_action_payload(action), "status": _status_payload(backend)})
    except Exception as exc:
        return _json_error(exc)


@app.post("/api/belief/update")
async def update_belief(predicate: str = Form(...), value: str = Form(...)):
    backend = _backend_required()
    try:
        normalized_value = value.strip().lower()
        if normalized_value not in {"true", "false", "unknown"}:
            raise ValueError("Belief value must be one of: true, false, unknown.")

        async with BACKEND_LOCK:
            if backend.is_baseline:
                raise ValueError("Baseline planner does not have editable belief state.")
            belief_state = getattr(backend.planner, "belief_state", None)
            if belief_state is None:
                raise ValueError("Current planner does not expose a belief state.")
            if predicate not in belief_state:
                raise ValueError(f"Unknown belief predicate: {predicate}")
            belief_state[predicate] = normalized_value
            _sync_belief_state_logs(backend, predicate)
            return _json_ok({"status": _status_payload(backend)})
    except Exception as exc:
        return _json_error(exc)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the integrated PAW planning system.")
    parser.add_argument("--config_yaml", type=str, default=None)

    for key in [
        "task_domain_name",
        "base_cfg_path",
        "predictor_cfg_path",
        "sft_predictor_checkpoint_path",
        "planner_cfg_path",
        "sft_planner_checkpoint_path",
        "output_dir",
        "data_dir",
        "operator_version_name",
        "planner_type",
        "language_goal",
    ]:
        parser.add_argument(f"--{key}", type=str, default=None)

    parser.add_argument("--is_baseline", type=_str2bool, default=None)
    parser.add_argument("--use_action_history", type=_str2bool, default=None)
    parser.add_argument("--planner_world_model", type=_str2bool, default=None)
    parser.add_argument("--goal_from_action_sequence", type=_str2bool, default=None)
    parser.add_argument("--goal_from_state_summary", type=_str2bool, default=None)

    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--rephrase_engine", type=str, default=None)
    parser.add_argument("--ssl_keyfile", type=str, default=None)
    parser.add_argument("--ssl_certfile", type=str, default=None)
    return parser


def main():
    global APP_CONFIG
    args = build_arg_parser().parse_args()
    APP_CONFIG = build_config_from_args(args)

    import uvicorn

    run_kwargs = {
        "app": app,
        "host": APP_CONFIG["server"].get("host", "0.0.0.0"),
        "port": int(APP_CONFIG["server"].get("port", 8000)),
    }
    if args.ssl_keyfile:
        run_kwargs["ssl_keyfile"] = args.ssl_keyfile
    if args.ssl_certfile:
        run_kwargs["ssl_certfile"] = args.ssl_certfile
    uvicorn.run(**run_kwargs)


if __name__ == "__main__":
    main()
