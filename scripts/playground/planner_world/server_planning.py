"""
FastAPI server for online planning backend.

This wraps the PlanningBackend from online_planning.py and exposes it via REST API.
"""

import io
import json
import os
import sys
import argparse
from pathlib import Path
from typing import Optional
from datetime import datetime

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# Add the planner_world directory to path for imports
PLANNER_WORLD_DIR = Path(__file__).parent / "playground" / "planner_world"
sys.path.insert(0, str(PLANNER_WORLD_DIR))

# Try to import from online_planning_ec2 first, fallback to online_planning
try:
    from online_planning_ec2 import PlanningBackend
except ImportError:
    from online_planning import PlanningBackend

app = FastAPI(title="PAW Online Planning API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global backend instance (initialized on startup)
backend: Optional[PlanningBackend] = None
session_start_time: Optional[datetime] = None
language_goal: Optional[str] = None

# UI feature flags (set via command-line arguments)
# These will be set in the main block before the server starts
SHOW_STATIC_CAPTURE = True  # Show file input / "choose file"
SHOW_LIVE_PREVIEW = True    # Show live camera preview section
SHOW_DEBUG_INFO = True      # Show debug info button
PLANNER_TYPE = "baseline"   # Planner type: "baseline" or "intuitiveplanning"
MAX_IMAGE_SIZE = 1024        # Maximum image dimension (width or height) for resizing to reduce vision tokens


def initialize_backend(
    planner_type: str = "baseline",
    use_intuitive: bool = False,
):
    """
    Initialize the planning backend with EC2-appropriate paths.
    
    Args:
        planner_type: "baseline" or "intuitiveplanning"
        use_intuitive: If True, use intuitive planning configs
    """
    global backend
    
    # EC2 paths (adapt from viscam paths)
    home_dir = os.path.expanduser("~")
    base_dir = os.path.join(home_dir, "paw")
    
    # Task domain
    task_domain_name = "boil_water"
    
    # Data directories - download operators from S3 if not cached locally
    s3_operators_path = "s3://your-model-bucket/boil_water/operators_gpt4o"
    local_data_dir = os.path.join(home_dir, "paw_data", "boil_water", "collection_c")
    local_operators_path = os.path.join(local_data_dir, "operators_gpt4o")
    # Download operators from S3 if not already cached
    if not os.path.exists(local_operators_path) or len(os.listdir(local_operators_path)) == 0:
        print(f"[SERVER] Downloading operators from S3: {s3_operators_path}")
        os.makedirs(local_operators_path, exist_ok=True)
        import subprocess
        subprocess.run(["aws", "s3", "cp", s3_operators_path, local_operators_path, "--recursive"], check=True)
    data_dir = local_data_dir
    operator_version_name = "operators_gpt4o"
    
    # Config paths
    base_cfg_path = os.path.join(base_dir, "configs", "base.yaml")
    
    # Output directory
    output_dir = os.path.join(home_dir, "paw_data", "boil_water", "experiments", "online_planning")
    os.makedirs(output_dir, exist_ok=True)
    
    if use_intuitive or planner_type.lower() == "intuitiveplanning":
        # INTUITIVE PLANNING: Has both predictor and planner
        planner_type = "intuitiveplanning"
        predictor_cfg_path = os.path.join(
            base_dir, "configs", "boil_water", "online_planning", 
            "predicator", "qwen3vl_8b_instruct_bnb_4b.yaml"
        )
        sft_predictor_checkpoint_path = None  # Use zero-shot for predictor
        planner_cfg_path = os.path.join(
            base_dir, "configs", "boil_water", "online_planning",
            "planner", "qwen3vl_8b_instruct_bnb_4b.yaml"
        )
        # Download checkpoint from S3 if not cached locally
        s3_checkpoint_path = "s3://your-model-bucket/boil_water/plan_generation/intuitive/checkpoint-132"
        local_checkpoint_path = os.path.join(home_dir, "paw_ckpts", "checkpoint-132-intuitive")
        if not os.path.exists(local_checkpoint_path) or not os.path.exists(os.path.join(local_checkpoint_path, "adapter_model.safetensors")):
            print(f"[SERVER] Downloading checkpoint from S3: {s3_checkpoint_path}")
            os.makedirs(local_checkpoint_path, exist_ok=True)
            import subprocess
            subprocess.run(["aws", "s3", "cp", s3_checkpoint_path, local_checkpoint_path, "--recursive"], check=True)
        sft_planner_checkpoint_path = local_checkpoint_path
    else:
        # BASELINE PLANNING: Only planner
        planner_type = "baseline"
        predictor_cfg_path = None
        sft_predictor_checkpoint_path = None
        planner_cfg_path = os.path.join(
            base_dir, "configs", "boil_water", "online_planning",
            "planner", "qwen3vl_8b_instruct_bnb_4b.yaml"
        )
        # Download checkpoint from S3 if not cached locally
        s3_checkpoint_path = "s3://your-model-bucket/boil_water/plan_generation/baseline/checkpoint-132"
        local_checkpoint_path = os.path.join(home_dir, "paw_ckpts", "checkpoint-132-baseline")
        if not os.path.exists(local_checkpoint_path) or not os.path.exists(os.path.join(local_checkpoint_path, "adapter_model.safetensors")):
            print(f"[SERVER] Downloading checkpoint from S3: {s3_checkpoint_path}")
            os.makedirs(local_checkpoint_path, exist_ok=True)
            import subprocess
            subprocess.run(["aws", "s3", "cp", s3_checkpoint_path, local_checkpoint_path, "--recursive"], check=True)
        sft_planner_checkpoint_path = local_checkpoint_path
    
    try:
        backend = PlanningBackend(
            task_domain_name=task_domain_name,
            base_cfg_path=base_cfg_path,
            predictor_cfg_path=predictor_cfg_path,
            sft_predictor_checkpoint_path=sft_predictor_checkpoint_path,
            planner_cfg_path=planner_cfg_path,
            sft_planner_checkpoint_path=sft_planner_checkpoint_path,
            output_dir=output_dir,
            data_dir=data_dir,
            operator_version_name=operator_version_name,
            planner_type=planner_type,
        )
        print(f"[SERVER] Planning backend initialized: {planner_type}")
        return True
    except Exception as e:
        print(f"[SERVER] Failed to initialize backend: {e}")
        import traceback
        traceback.print_exc()
        return False


@app.on_event("startup")
async def startup_event():
    """Initialize backend on server startup."""
    # Use planner type from module-level variable (set via command-line args)
    use_intuitive = (PLANNER_TYPE.lower() == "intuitiveplanning")
    success = initialize_backend(planner_type=PLANNER_TYPE, use_intuitive=use_intuitive)
    if not success:
        print("[SERVER] WARNING: Backend initialization failed. Some endpoints may not work.")


@app.get("/")
async def index():
    """Planning interface with complete workflow."""
    # Build HTML with conditional elements based on flags
    static_capture_html = ""
    live_preview_html = ""
    debug_button_html = ""
    
    if SHOW_STATIC_CAPTURE:
        static_capture_html = """
          <p style="color: #666; font-size: 14px; margin: 10px 0;">Capture an image first (required), then click Start:</p>
          <input type="file" id="startupCameraInput" accept="image/*" capture="environment" onchange="previewImageStartup(this)" style="margin: 10px 0;" required>
          <img id="startupImagePreview" class="camera-preview" alt="Preview" style="max-width: 200px;">
        """
    
    if SHOW_LIVE_PREVIEW:
        live_preview_html = """
          <!-- Live camera preview -->
          <div style="margin-top: 10px;">
            <div id="startupCameraContainer" style="position: relative;">
              <video id="startupVideo" autoplay playsinline muted style="width: 100%; max-width: 100%; border-radius: 12px; margin: 16px 0; box-shadow: 0 4px 20px rgba(0,0,0,0.15); border: 2px solid #e1e8ed; background: #000; object-fit: cover; min-height: 300px; display: none;"></video>
              <div id="startupCameraLoading" style="text-align: center; color: #5a67d8; padding: 20px; background: #edf2f7; border-radius: 8px; margin: 16px 0;">
                <p>Click to enable live camera preview:</p>
                <button class="btn-capture" id="enableCameraBtn" onclick="window.requestCameraAccess(); return false;" style="margin-top: 10px; padding: 12px 24px; font-size: 16px;">Enable Live Preview</button>
              </div>
            </div>
            <canvas id="startupCanvas"></canvas>
            """ + ("""<img id="startupImagePreview" class="camera-preview" alt="Preview" style="max-width: 200px; display: none;">""" if not SHOW_STATIC_CAPTURE else "") + """
            <button class="btn-capture" id="startupCaptureBtn" onclick="captureStartupImage()" disabled style="margin-top: 10px;">Capture from Live Preview</button>
          </div>
        """
    
    if SHOW_DEBUG_INFO:
        debug_button_html = """
          <!-- Debug Toggle -->
          <button class="debug-toggle" onclick="toggleDebug()" style="margin-bottom: 10px;">Show Debug Info</button>
          <div id="debugDisplay"></div>
        """
    
    html = """
    <!DOCTYPE html>
    <html>
      <head>
        <title>PAW Online Planning</title>
          <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
        <style>
          * { 
            box-sizing: border-box; 
            -webkit-tap-highlight-color: transparent;
          }
          body { 
            font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif; 
            max-width: 100%; 
            margin: 0; 
            padding: 0;
            background: #edf2f7;
            min-height: 100vh;
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
          }
          .app-container {
            max-width: 100%;
            margin: 0 auto;
            padding: 20px;
            min-height: 100vh;
          }
          @media (orientation: landscape) {
            .app-container {
              max-width: 100%;
              padding: 5px;
            }
            .container {
              padding: 8px;
              margin-bottom: 6px;
            }
            h1 {
              font-size: 18px;
              margin: 4px 0;
            }
            h2 {
              font-size: 14px;
              margin: 8px 0 4px 0;
            }
            .camera-section {
              display: flex;
              flex-direction: row;
              gap: 8px;
              align-items: flex-start;
            }
            .camera-section > *:not(details) {
              flex: 1;
            }
            .camera-preview, video {
              max-width: 40%;
              max-height: 180px;
              margin: 4px 0;
            }
            .button-group {
              flex-direction: row;
              gap: 4px;
            }
            .button-group button {
              flex: 1;
              padding: 8px 12px;
              font-size: 12px;
            }
            button {
              padding: 8px 12px;
              font-size: 13px;
              min-height: 36px;
            }
            .goal-display {
              padding: 8px 12px;
              margin: 8px 0;
            }
            .goal-text {
              font-size: 14px;
            }
            .action-display {
              padding: 12px;
              margin: 8px 0;
            }
            .action-name {
              font-size: 14px;
              margin-bottom: 8px;
            }
            textarea {
              height: 60px;
              padding: 8px;
              font-size: 13px;
            }
            input[type="text"], input[type="file"] {
              padding: 8px;
              font-size: 13px;
              margin: 4px 0;
            }
            p {
              font-size: 12px;
              margin: 6px 0;
            }
            #statusDisplay {
              margin: 8px 0;
            }
            .error, .loading {
              padding: 8px 12px;
              font-size: 12px;
            }
          }
          .container {
            background: white;
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.12);
            border: 1px solid rgba(255,255,255,0.18);
            backdrop-filter: blur(10px);
          }
          h1 { 
            color: #1a1a1a; 
            margin-top: 0; 
            font-size: 28px;
            font-weight: 700;
            letter-spacing: -0.5px;
          }
          h2 { 
            color: #2c3e50; 
            font-size: 20px; 
            margin: 20px 0 12px 0; 
            font-weight: 600;
          }
          .goal-display {
            background: #5a67d8;
            padding: 18px 20px;
            border-radius: 12px;
            margin: 16px 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
          }
          .goal-text { 
            font-weight: 600; 
            font-size: 17px; 
            color: white;
            flex: 1;
            margin-right: 12px;
          }
          .action-display {
            background: #f7fafc;
            padding: 20px;
            border-radius: 12px;
            margin: 16px 0;
            border: 1px solid #e2e8f0;
          }
          .action-name {
            font-size: 19px;
            font-weight: 600;
            color: #2c3e50;
            margin-bottom: 16px;
            line-height: 1.4;
          }
          .button-group {
            display: flex;
            flex-direction: column;
            gap: 12px;
            margin-top: 16px;
          }
          button {
            padding: 16px 24px;
            border: none;
            border-radius: 12px;
            font-size: 17px;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.2s ease;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
            -webkit-appearance: none;
            min-height: 50px;
            touch-action: manipulation;
          }
          button:active {
            transform: scale(0.98);
            box-shadow: 0 2px 8px rgba(0,0,0,0.2);
          }
          button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
          }
          .btn-complete {
            background: #4a90e2;
            color: white;
          }
          .btn-complete:active { background: #357abd; }
          .btn-reject {
            background: #e74c3c;
            color: white;
          }
          .btn-reject:active { background: #c0392b; }
          .btn-start {
            background: #5a67d8;
            color: white;
            width: 100%;
            margin-top: 16px;
            font-size: 18px;
            padding: 18px 24px;
          }
          .btn-start:active { 
            background: #4c51bf; 
          }
          input[type="text"], textarea, input[type="file"] {
            width: 100%;
            padding: 14px 16px;
            border: 2px solid #e1e8ed;
            border-radius: 12px;
            font-size: 16px;
            margin: 8px 0;
            font-family: inherit;
            transition: all 0.2s ease;
            background: #f8f9fa;
          }
          input[type="text"]:focus, textarea:focus {
            outline: none;
            border-color: #667eea;
            background: white;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
          }
          input[type="file"] {
            padding: 12px;
            background: white;
            border: 2px dashed #667eea;
            cursor: pointer;
          }
          textarea {
            height: 100px;
            resize: vertical;
            line-height: 1.5;
          }
          .camera-section {
            margin: 20px 0;
          }
          .camera-preview {
            width: 100%;
            max-width: 100%;
            border-radius: 12px;
            margin: 16px 0;
            display: none;
            box-shadow: 0 4px 20px rgba(0,0,0,0.15);
            border: 2px solid #e1e8ed;
          }
          @media (orientation: landscape) {
            .camera-preview {
              max-width: 40%;
              max-height: 180px;
              aspect-ratio: 16/9;
              object-fit: cover;
            }
          }
          video {
            width: 100%;
            max-width: 100%;
            border-radius: 12px;
            margin: 16px 0;
            box-shadow: 0 4px 20px rgba(0,0,0,0.15);
            border: 2px solid #e1e8ed;
            background: #000;
            object-fit: cover;
          }
          @media (orientation: landscape) {
            video {
              max-width: 40%;
              max-height: 180px;
              aspect-ratio: 16/9;
            }
          }
          canvas {
            display: none;
          }
          .btn-capture {
            background: #718096;
            color: white;
            width: 100%;
            margin-top: 12px;
            font-size: 18px;
            padding: 18px 24px;
          }
          .btn-capture:active { 
            background: #4a5568; 
          }
          .stats {
            background: #fef5e7;
            padding: 24px;
            border-radius: 12px;
            margin: 16px 0;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
            border: 1px solid #f6e05e;
          }
          .stats h3 { 
            margin-top: 0; 
            color: #2c3e50;
            font-size: 22px;
            font-weight: 600;
          }
          .stats p {
            margin: 12px 0;
            color: #34495e;
            font-size: 15px;
            line-height: 1.6;
          }
          .hidden { display: none; }
          .error {
            background: #fed7d7;
            color: #c53030;
            padding: 14px 18px;
            border-radius: 12px;
            margin: 12px 0;
            font-weight: 500;
            border: 1px solid #fc8181;
          }
          .loading {
            text-align: center;
            padding: 24px;
            color: #5a67d8;
            font-size: 16px;
            font-weight: 500;
          }
          .loading::after {
            content: '...';
            animation: dots 1.5s steps(4, end) infinite;
          }
          @keyframes dots {
            0%, 20% { content: '.'; }
            40% { content: '..'; }
            60%, 100% { content: '...'; }
          }
          .intervention-input {
            margin-top: 16px;
            padding-top: 16px;
            border-top: 2px solid #e1e8ed;
          }
          #statusDisplay {
            margin: 16px 0;
          }
          #debugDisplay {
            background: #fff3cd;
            border: 2px solid #ffc107;
            border-radius: 8px;
            padding: 12px;
            margin: 16px 0;
            font-size: 13px;
            font-family: monospace;
            max-height: 200px;
            overflow-y: auto;
            display: none;
          }
          #debugDisplay.show {
            display: block;
          }
          #debugDisplay .debug-entry {
            margin: 4px 0;
            padding: 4px;
            border-left: 3px solid #ffc107;
            padding-left: 8px;
          }
          #debugDisplay .debug-error {
            border-left-color: #dc3545;
            background: #f8d7da;
          }
          #debugDisplay .debug-success {
            border-left-color: #28a745;
            background: #d4edda;
          }
          .debug-toggle {
            background: #ffc107;
            color: #000;
            padding: 8px 16px;
            border: none;
            border-radius: 6px;
            font-size: 12px;
            cursor: pointer;
            margin: 10px 0;
          }
          p {
            color: #5a6c7d;
            font-size: 15px;
            line-height: 1.6;
            margin: 12px 0;
          }
          #startupImageRequired {
            color: #eb3349;
            font-size: 14px;
            margin-top: 8px;
            font-weight: 500;
            padding: 8px 12px;
            background: #fff5f5;
            border-radius: 8px;
            border-left: 3px solid #eb3349;
          }
          @media (max-width: 480px) {
            .app-container {
              padding: 12px;
            }
            .container {
              padding: 20px;
              border-radius: 12px;
            }
            h1 {
              font-size: 24px;
            }
            h2 {
              font-size: 18px;
            }
            button {
              padding: 14px 20px;
              font-size: 16px;
            }
          }
          @media (orientation: landscape) and (max-height: 500px) {
            .app-container {
              padding: 3px;
            }
            .container {
              padding: 6px;
              margin-bottom: 4px;
            }
            h1 {
              font-size: 16px;
              margin: 2px 0;
            }
            h2 {
              font-size: 13px;
              margin: 6px 0 3px 0;
            }
            button {
              padding: 6px 10px;
              font-size: 12px;
              min-height: 32px;
            }
            .goal-display {
              padding: 6px 10px;
              margin: 6px 0;
            }
            .goal-text {
              font-size: 13px;
            }
            .action-display {
              padding: 8px;
              margin: 6px 0;
            }
            .action-name {
              font-size: 13px;
              margin-bottom: 6px;
            }
            textarea {
              height: 50px;
              padding: 6px;
              font-size: 12px;
            }
            input[type="text"], input[type="file"] {
              padding: 6px;
              font-size: 12px;
              margin: 3px 0;
            }
            .camera-preview, video {
              max-height: 150px;
            }
            p {
              font-size: 11px;
              margin: 4px 0;
            }
          }
        </style>
      </head>
      <body>
        <div class="app-container">
          <h1>PAW Online Planning</h1>
        
        <!-- Startup: Set Language Goal -->
        <div id="startupSection" class="container">
          <h2>Set Your Goal</h2>
          <textarea id="languageGoalInput" placeholder="e.g., Boil water in the kettle" required></textarea>
          """ + ("""<p style="color: #666; font-size: 14px; margin: 10px 0;">Capture an image first (required), then click Start:</p>""" if (SHOW_STATIC_CAPTURE or SHOW_LIVE_PREVIEW) else "") + """
          """ + debug_button_html + """
          """ + static_capture_html + """
          """ + live_preview_html + """
          <button class="btn-start" id="startSessionBtn" onclick="startSession()" disabled>Start Planning Session</button>
          <p id="startupImageRequired" style="color: #f44336; font-size: 14px; margin-top: 5px; display: none;">You must capture an initial image to begin</p>
        </div>
        
        <!-- Main Planning Interface -->
        <div id="mainSection" class="container hidden">
          <!-- Overall Goal Display -->
          <div class="goal-display">
            <span class="goal-text" id="overallGoalDisplay"></span>
            <button class="btn-complete" onclick="completeOverallGoal()">Complete</button>
          </div>
          
          <!-- Camera Section -->
          <div class="camera-section">
            <h2>Current State</h2>
            """ + ("""<!-- Primary: File input (works reliably) -->
            <input type="file" id="cameraInput" accept="image/*" capture="environment" onchange="previewImage(this)">
            <img id="imagePreview" class="camera-preview" alt="Preview">""" if SHOW_STATIC_CAPTURE else ("""<img id="imagePreview" class="camera-preview" alt="Preview" style="display: none;">""" if SHOW_LIVE_PREVIEW else "")) + """
            """ + ("""<!-- Live camera preview -->
            <div style="margin-top: 10px;">
              <div id="mainCameraContainer" style="position: relative;">
                <video id="cameraVideo" autoplay playsinline muted style="width: 100%; max-width: 100%; border-radius: 12px; margin: 16px 0; box-shadow: 0 4px 20px rgba(0,0,0,0.15); border: 2px solid #e1e8ed; background: #000; object-fit: cover; min-height: 300px; display: none;"></video>
                <div id="mainCameraLoading" style="text-align: center; color: #5a67d8; padding: 20px; background: #edf2f7; border-radius: 8px; margin: 16px 0;">
                  <p>Click to enable live camera preview:</p>
                  <button class="btn-capture" onclick="requestMainCameraAccess(); return false;" style="margin-top: 10px; padding: 12px 24px; font-size: 16px;">Enable Live Preview</button>
                </div>
              </div>
              <canvas id="cameraCanvas"></canvas>
              <button class="btn-capture" id="captureBtn" onclick="captureImage()" disabled style="margin-top: 10px;">Capture from Live Preview</button>
            </div>""" if SHOW_LIVE_PREVIEW else "") + """
            
            <p id="imageUploadPrompt" style="color: #5a67d8; font-size: 14px; font-weight: 500; margin-top: 12px; display: none; text-align: center; padding: 12px; background: #edf2f7; border-radius: 8px;">Please upload a new image to continue</p>
            <button class="btn-start" onclick="observeAndPlan()" style="margin-top: 10px; display: none;" id="startPlanningBtn">Start Planning</button>
          </div>
          
          <!-- Current Action Display -->
          <div id="actionSection" class="hidden">
            <h2>Next Action</h2>
            <div class="action-display">
              <div class="action-name" id="actionNameDisplay"></div>
              <!-- Regular action buttons (Accept/Reject) -->
              <div id="regularActionButtons" class="button-group">
                <button class="btn-complete" onclick="performAction()">Complete Action</button>
                <button class="btn-reject" onclick="showRejectInput()">Reject</button>
              </div>
              <!-- Info gathering buttons (Yes/No) -->
              <div id="infoGatheringButtons" class="button-group hidden">
                <button class="btn-complete" onclick="performInfoGatheringAction('yes')">Yes</button>
                <button class="btn-reject" onclick="performInfoGatheringAction('no')" style="margin-top: 10px;">No</button>
              </div>
              <div id="rejectInputSection" class="intervention-input hidden">
                <input type="text" id="interventionInput" placeholder="Reason for rejection (e.g., the kettle is not on the stove)">
                <button class="btn-reject" onclick="rejectAction()" style="margin-top: 5px; width: 100%;">Submit Rejection</button>
              </div>
            </div>
          </div>
          
          <!-- Status/Error Display -->
          <div id="statusDisplay"></div>
          
          <!-- Debug Display -->
          """ + ("""<div style="margin-top: 20px;">
            <button class="debug-toggle" onclick="toggleDebug()">Show Debug Info</button>
            <div id="debugDisplay"></div>
          </div>""" if SHOW_DEBUG_INFO else "") + """
        </div>
        
        <!-- Statistics Display (when complete) -->
        <div id="statsSection" class="container hidden">
          <div class="stats">
            <h3>Session Complete!</h3>
            <p><strong>Goal:</strong> <span id="statsGoal"></span></p>
            <p><strong>Time Taken:</strong> <span id="statsTime"></span></p>
            <p><strong>Session Directory:</strong> <span id="statsSession"></span></p>
            <button onclick="resetToStart()" style="margin-top: 20px; padding: 12px 24px; font-size: 16px; background-color: #4CAF50; color: white; border: none; border-radius: 5px; cursor: pointer;">Back to Start</button>
          </div>
        </div>
        
        <script>
          let currentLanguageGoal = '';
          let sessionStartTime = null;
          let currentImageFile = null;
          let lastUsedImageFile = null; // Track the last image used for an action
          let currentAction = null;
          let isInfoGathering = false;
          let startupStream = null;
          let cameraStream = null;
          
          // Debug logging
          function debugLog(message, type = 'info') {
            const debugDisplay = document.getElementById('debugDisplay');
            if (!debugDisplay) return;
            
            const entry = document.createElement('div');
            entry.className = 'debug-entry' + (type === 'error' ? ' debug-error' : type === 'success' ? ' debug-success' : '');
            const timestamp = new Date().toLocaleTimeString();
            entry.textContent = `[${timestamp}] ${message}`;
            debugDisplay.appendChild(entry);
            debugDisplay.scrollTop = debugDisplay.scrollHeight;
            debugDisplay.classList.add('show');
            
            console.log(`[DEBUG ${type.toUpperCase()}]`, message);
          }
          
          function toggleDebug() {
            const debugDisplay = document.getElementById('debugDisplay');
            if (debugDisplay) {
              debugDisplay.classList.toggle('show');
            }
          }
          
          // Catch and display JavaScript errors
          window.addEventListener('error', function(event) {
            debugLog(`JavaScript Error: ${event.message} at ${event.filename}:${event.lineno}`, 'error');
            showStatus('JavaScript Error: ' + event.message, 'error');
          });
          
          window.addEventListener('unhandledrejection', function(event) {
            debugLog(`Unhandled Promise Rejection: ${event.reason}`, 'error');
            showStatus('Error: ' + event.reason, 'error');
          });
          
          // Pass server flags to JavaScript
          const SHOW_LIVE_PREVIEW_FLAG = """ + str(SHOW_LIVE_PREVIEW).lower() + """;
          
          // Make requestCameraAccess available globally for onclick handlers
          window.requestCameraAccess = async function() {
            console.log('[CAMERA] requestCameraAccess called from global scope');
            debugLog('requestCameraAccess function called!', 'info');
            const loadingMsg = document.getElementById('startupCameraLoading');
            const button = document.getElementById('enableCameraBtn');
            
            if (!button) {
              console.error('[CAMERA] Enable Camera button not found!');
              debugLog('ERROR: Enable Camera button not found in requestCameraAccess!', 'error');
              showStatus('Error: Button not found', 'error');
              return;
            }
            
            // Immediate visual feedback
            button.disabled = true;
            button.textContent = 'Requesting permission...';
            console.log('[CAMERA] Button disabled, requesting permission...');
            debugLog('Button text changed to "Requesting permission..."', 'info');
            
            if (loadingMsg) {
              loadingMsg.innerHTML = '<p>Requesting camera permission... Please allow when prompted.</p>';
            }
            showStatus('Requesting camera permission...', 'loading');
            debugLog('Status messages updated', 'info');
            
            try {
              debugLog('Calling initializeStartupCamera...', 'info');
              await initializeStartupCamera();
            } catch (error) {
              console.error('[CAMERA] Error:', error);
              debugLog('Error in requestCameraAccess: ' + error.message, 'error');
              showStatus('Error: ' + error.message, 'error');
              button.disabled = false;
              button.textContent = 'Enable Live Preview';
            }
          };
          
          // Initialize camera streams on page load
          window.addEventListener('DOMContentLoaded', async function() {
            debugLog('Page loaded', 'info');
            debugLog('User agent: ' + navigator.userAgent, 'info');
            debugLog('HTTPS: ' + (window.location.protocol === 'https:' ? 'Yes' : 'No'), window.location.protocol === 'https:' ? 'success' : 'error');
            debugLog('MediaDevices API available: ' + (navigator.mediaDevices ? 'Yes' : 'No'), navigator.mediaDevices ? 'success' : 'error');
            
            // Add event listener to Enable Camera button FIRST (before auto-start)
            const enableBtn = document.getElementById('enableCameraBtn');
            if (enableBtn) {
              debugLog('Found Enable Camera button, attaching click handler', 'info');
              enableBtn.addEventListener('click', function(e) {
                e.preventDefault();
                e.stopPropagation();
                console.log('[CAMERA] Button clicked via addEventListener');
                debugLog('Enable Camera button clicked (via addEventListener)', 'info');
                window.requestCameraAccess();
                return false;
              });
              // Also set onclick as backup
              enableBtn.onclick = function(e) {
                e.preventDefault();
                e.stopPropagation();
                console.log('[CAMERA] Button clicked via onclick');
                debugLog('Enable Camera button clicked (via onclick)', 'info');
                window.requestCameraAccess();
                return false;
              };
            } else {
              debugLog('ERROR: Enable Camera button not found!', 'error');
            }
            
            // Auto-start camera if live preview is enabled (after setting up button handlers)
            if (SHOW_LIVE_PREVIEW_FLAG === 'true') {
              debugLog('Auto-starting camera (live preview enabled)', 'info');
              // Small delay to ensure button handlers are set up
              setTimeout(async () => {
                try {
                  await window.requestCameraAccess();
                } catch (error) {
                  debugLog('Auto-start failed: ' + error.message, 'error');
                  // Don't show error to user - they can still click the button
                  // Re-enable button if auto-start fails
                  if (enableBtn) {
                    enableBtn.disabled = false;
                    enableBtn.textContent = 'Enable Live Preview';
                  }
                }
              }, 100);
            } else {
              debugLog('Live preview disabled, waiting for user to enable camera', 'info');
            }
            
            // Test if JavaScript is working
            debugLog('JavaScript is working!', 'success');
            
            const mainBtn = document.getElementById('mainCameraLoading');
            if (mainBtn) {
              const mainEnableBtn = mainBtn.querySelector('button');
              if (mainEnableBtn) {
                mainEnableBtn.addEventListener('click', function(e) {
                  e.preventDefault();
                  e.stopPropagation();
                  debugLog('Enable main camera button clicked', 'info');
                  requestMainCameraAccess();
                  return false;
                });
              }
            }
          });
          
          // Note: requestCameraAccess is now defined as window.requestCameraAccess above
          // This ensures it's accessible from onclick handlers
          
          async function initializeStartupCamera() {
            debugLog('Initializing startup camera...', 'info');
            const video = document.getElementById('startupVideo');
            const loadingMsg = document.getElementById('startupCameraLoading');
            const captureBtn = document.getElementById('startupCaptureBtn');
            
            if (!video) {
              console.error('Video element not found');
              return;
            }
            
            if (loadingMsg) {
              loadingMsg.innerHTML = '<p>Requesting camera permission...</p>';
            }
            
            try {
              // Check if getUserMedia is available
              if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                const errorMsg = 'Camera API not available. This site requires HTTPS for camera access.';
                debugLog(errorMsg, 'error');
                throw new Error(errorMsg);
              }
              
              debugLog('Requesting camera permission...', 'info');
              showStatus('Waiting for camera permission... Please check for a popup.', 'loading');
              
              // For iOS Safari, we need to request permission in a very specific way
              // Try with simpler constraints first
              let stream;
              try {
                // First try: back camera (environment) - explicit request
                debugLog('Attempting back camera request (environment)...', 'info');
                stream = await navigator.mediaDevices.getUserMedia({ 
                  video: { 
                    facingMode: 'environment'
                  } 
                });
                debugLog('Back camera request succeeded', 'success');
              } catch (err1) {
                debugLog('Back camera request failed: ' + err1.name + ' - ' + err1.message, 'error');
                try {
                  // Second try: with ideal facingMode
                  debugLog('Attempting request with ideal facingMode...', 'info');
                  stream = await navigator.mediaDevices.getUserMedia({ 
                    video: { 
                      facingMode: { ideal: 'environment' }
                    } 
                  });
                  debugLog('Ideal facingMode request succeeded', 'success');
                } catch (err2) {
                  debugLog('Ideal facingMode request failed: ' + err2.name + ' - ' + err2.message, 'error');
                  // Last resort: simple video (may default to front camera)
                  debugLog('Attempting simple video request (fallback)...', 'info');
                  stream = await navigator.mediaDevices.getUserMedia({ 
                    video: true
                  });
                  debugLog('Simple video request succeeded (may be front camera)', 'success');
                }
              }
              
              debugLog('Camera permission granted, stream obtained', 'success');
              showStatus('Camera permission granted!', '');
              
              startupStream = stream;
              video.srcObject = stream;
              
              // Show video element
              video.style.display = 'block';
              
              // Enable capture button immediately when we have a stream
              if (captureBtn) {
                captureBtn.disabled = false;
                captureBtn.style.opacity = '1';
                debugLog('Capture button enabled', 'success');
              }
              
              // Wait for video metadata and play
              return new Promise((resolve, reject) => {
                const playTimeout = setTimeout(() => {
                  debugLog('Video playback timeout, but stream is available', 'info');
                  // Don't reject - stream is available, button is enabled
                  if (loadingMsg) loadingMsg.style.display = 'none';
                  showStatus('Camera is ready!', '');
                  resolve();
                }, 5000);
                
                video.onloadedmetadata = function() {
                  debugLog('Video metadata loaded, starting playback...', 'info');
                  video.play().then(() => {
                    clearTimeout(playTimeout);
                    if (loadingMsg) loadingMsg.style.display = 'none';
                    debugLog('Camera stream started successfully!', 'success');
                    showStatus('Camera is ready!', '');
                    resolve();
                  }).catch(err => {
                    clearTimeout(playTimeout);
                    debugLog('Error playing video: ' + err.message + ' (but stream is available)', 'info');
                    // Don't reject - stream is available, button is enabled
                    if (loadingMsg) loadingMsg.style.display = 'none';
                    showStatus('Camera is ready!', '');
                    resolve();
                  });
                };
                
                video.onerror = function(err) {
                  clearTimeout(playTimeout);
                  debugLog('Video element error: ' + (err.message || 'Unknown error'), 'error');
                  if (loadingMsg) {
                    loadingMsg.innerHTML = '<p style="color: #eb3349;">Video error. Please refresh and try again.</p><button class="btn-capture" onclick="requestCameraAccess()" style="margin-top: 10px; padding: 12px 24px; font-size: 16px;">Try Again</button>';
                  }
                  reject(err);
                };
              });
              
            } catch (error) {
              let errorMsg = 'Camera access failed. ';
              
              if (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError') {
                errorMsg += 'Please allow camera permissions in your browser settings and refresh the page.';
                debugLog('Permission denied: ' + errorMsg, 'error');
              } else if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
                errorMsg += 'No camera found. Please check your device.';
                debugLog('No camera found: ' + errorMsg, 'error');
              } else if (error.message && error.message.includes('HTTPS')) {
                errorMsg += 'This site requires HTTPS for camera access.';
                debugLog('HTTPS required: ' + errorMsg, 'error');
              } else {
                errorMsg += error.message || 'Unknown error occurred.';
                debugLog('Camera error: ' + error.name + ' - ' + errorMsg, 'error');
              }
              
              if (loadingMsg) {
                loadingMsg.innerHTML = '<p style="color: #eb3349;">' + errorMsg + '</p><button class="btn-capture" onclick="requestCameraAccess()" style="margin-top: 10px; padding: 12px 24px; font-size: 16px;">Try Again</button>';
              }
              showStatus('Error: ' + errorMsg, 'error');
            }
          }
          
          async function requestMainCameraAccess() {
            console.log('requestMainCameraAccess called');
            try {
              await initializeMainCamera();
            } catch (error) {
              console.error('Error in requestMainCameraAccess:', error);
              showStatus('Error: ' + error.message, 'error');
            }
          }
          
          async function initializeMainCamera() {
            console.log('initializeMainCamera called');
            const video = document.getElementById('cameraVideo');
            const loadingMsg = document.getElementById('mainCameraLoading');
            const captureBtn = document.getElementById('captureBtn');
            
            if (!video) {
              console.error('Video element not found');
              return;
            }
            
            if (loadingMsg) {
              loadingMsg.innerHTML = '<p>Requesting camera permission...</p>';
            }
            
            try {
              // Check if getUserMedia is available
              if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                throw new Error('Camera API not available. This site requires HTTPS for camera access.');
              }
              
              // Request camera access
              const stream = await navigator.mediaDevices.getUserMedia({ 
                video: { 
                  facingMode: { ideal: 'environment' },
                  width: { ideal: 1920 },
                  height: { ideal: 1080 },
                  aspectRatio: { ideal: 16/9 }
                } 
              });
              
              cameraStream = stream;
              video.srcObject = stream;
              video.style.display = 'block';
              
              // Wait for video to be ready
              return new Promise((resolve, reject) => {
                video.onloadedmetadata = function() {
                  video.play().then(() => {
                    if (loadingMsg) loadingMsg.style.display = 'none';
                    if (captureBtn) {
                      captureBtn.disabled = false;
                      captureBtn.style.opacity = '1';
                    }
                    console.log('Main camera stream started successfully');
                    resolve();
                  }).catch(err => {
                    console.error('Error playing video:', err);
                    if (loadingMsg) {
                      loadingMsg.innerHTML = '<p style="color: #eb3349;">Error starting video. Please try again.</p>';
                    }
                    reject(err);
                  });
                };
                
                video.onerror = function(err) {
                  console.error('Video error:', err);
                  if (loadingMsg) {
                    loadingMsg.innerHTML = '<p style="color: #eb3349;">Video error. Please refresh and try again.</p>';
                  }
                  reject(err);
                };
              });
              
            } catch (error) {
              console.error('Error accessing camera:', error);
              let errorMsg = 'Camera access failed. ';
              
              if (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError') {
                errorMsg += 'Please allow camera permissions in your browser settings.';
              } else if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
                errorMsg += 'No camera found.';
              } else if (error.message && error.message.includes('HTTPS')) {
                errorMsg += 'This site requires HTTPS for camera access.';
              } else {
                errorMsg += error.message || 'Unknown error occurred.';
              }
              
              if (loadingMsg) {
                loadingMsg.innerHTML = '<p style="color: #eb3349;">' + errorMsg + '</p><button class="btn-capture" onclick="requestMainCameraAccess()" style="margin-top: 10px; padding: 12px 24px; font-size: 16px;">Try Again</button>';
              }
              showStatus('Error: ' + errorMsg, 'error');
            }
          }
          
          function captureStartupImage() {
            console.log('[CAPTURE] captureStartupImage() called');
            debugLog('captureStartupImage() called', 'info');
            const video = document.getElementById('startupVideo');
            const canvas = document.getElementById('startupCanvas');
            const preview = document.getElementById('startupImagePreview');
            
            if (!video) {
              console.error('[CAPTURE] Video element not found');
              debugLog('Video element not found', 'error');
              showStatus('Camera not found. Please refresh the page.', 'error');
              return;
            }
            
            console.log('[CAPTURE] Video element found. srcObject:', !!video.srcObject, 'videoWidth:', video.videoWidth, 'videoHeight:', video.videoHeight);
            debugLog('Video element found. srcObject: ' + (video.srcObject ? 'yes' : 'no') + ', videoWidth: ' + video.videoWidth + ', videoHeight: ' + video.videoHeight, 'info');
            
            // Check if we have a stream
            if (!video.srcObject) {
              console.error('[CAPTURE] No video stream found');
              debugLog('No video stream found', 'error');
              showStatus('Camera not ready. Please click "Enable Live Preview" first.', 'error');
              return;
            }
            
            // Try to get video dimensions - use default if not available
            let width = video.videoWidth;
            let height = video.videoHeight;
            
            // If dimensions aren't available yet, use the video element's display dimensions or defaults
            if (width === 0 || height === 0) {
              debugLog('Video dimensions not ready, using defaults', 'info');
              width = video.clientWidth || 640;
              height = video.clientHeight || 480;
              // Try to wait a bit for metadata
              if (video.readyState >= 2) {
                // Video has loaded metadata
                width = video.videoWidth || width;
                height = video.videoHeight || height;
              }
            }
            
            if (!canvas) {
              debugLog('Canvas element not found', 'error');
              showStatus('Canvas not found. Please refresh the page.', 'error');
              return;
            }
            
            debugLog('Setting canvas size: ' + width + 'x' + height, 'info');
            // Set canvas size to match video
            canvas.width = width;
            canvas.height = height;
            
            try {
              // Draw current video frame to canvas
              const ctx = canvas.getContext('2d');
              ctx.drawImage(video, 0, 0, width, height);
              debugLog('Video frame drawn to canvas', 'success');
            } catch (err) {
              debugLog('Error drawing to canvas: ' + err.message, 'error');
              showStatus('Error capturing image: ' + err.message, 'error');
              return;
            }
            
            // Convert canvas to blob and create File object
            try {
              canvas.toBlob(function(blob) {
                if (!blob) {
                  debugLog('Failed to create blob from canvas', 'error');
                  showStatus('Failed to capture image. Please try again.', 'error');
                  return;
                }
                
                debugLog('Blob created, size: ' + blob.size + ' bytes', 'success');
                // Use timestamp in filename to ensure each capture is unique
                const timestamp = Date.now();
                const file = new File([blob], `captured-image-${timestamp}.jpg`, { type: 'image/jpeg' });
                currentImageFile = file;
                
                // Also update the file input to match (for compatibility with startSession)
                const startupInput = document.getElementById('startupCameraInput');
                if (startupInput) {
                  try {
                    const dataTransfer = new DataTransfer();
                    dataTransfer.items.add(file);
                    startupInput.files = dataTransfer.files;
                    debugLog('File input updated', 'success');
                  } catch (e) {
                    debugLog('Could not update file input: ' + e.message, 'info');
                  }
                }
                
                // Show preview if element exists
                if (preview) {
                  preview.src = canvas.toDataURL('image/jpeg');
                  preview.style.display = 'block';
                  debugLog('Preview image displayed', 'success');
                }
                
                // Enable start button
                const startBtn = document.getElementById('startSessionBtn');
                if (startBtn) {
                  startBtn.disabled = false;
                  debugLog('Start button enabled', 'success');
                }
                
                // Hide error message
                const errorMsg = document.getElementById('startupImageRequired');
                if (errorMsg) {
                  errorMsg.style.display = 'none';
                }
                
                console.log('[CAPTURE] Image captured from live preview successfully!');
                debugLog('Image captured from live preview successfully!', 'success');
                showStatus('Image captured successfully!', '');
              }, 'image/jpeg', 0.95);
            } catch (err) {
              debugLog('Error converting canvas to blob: ' + err.message, 'error');
              showStatus('Error capturing image: ' + err.message, 'error');
            }
          }
          
          function captureImage() {
            const video = document.getElementById('cameraVideo');
            const canvas = document.getElementById('cameraCanvas');
            const preview = document.getElementById('imagePreview');
            const cameraInput = document.getElementById('cameraInput');
            
            if (!video || !video.videoWidth) {
              showStatus('Camera not ready. Please wait a moment.', 'error');
              return;
            }
            
            if (!canvas) {
              console.error('[CAPTURE] Canvas element not found');
              showStatus('Canvas not found. Please refresh the page.', 'error');
              return;
            }
            
            // Set canvas size to match video
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            
            // Draw current video frame to canvas
            const ctx = canvas.getContext('2d');
            ctx.drawImage(video, 0, 0);
            
            // Convert canvas to blob and create File object
            canvas.toBlob(function(blob) {
              // Use timestamp in filename to ensure each capture is unique
              const timestamp = Date.now();
              const file = new File([blob], `captured-image-${timestamp}.jpg`, { type: 'image/jpeg' });
              currentImageFile = file;
              console.log('[CAPTURE] Image captured from live preview:', file.name, 'size:', file.size, 'bytes');
              debugLog('Image captured from live preview: ' + file.name, 'success');
              
              // Also update the file input to match (for compatibility)
              if (cameraInput) {
                try {
                  const dataTransfer = new DataTransfer();
                  dataTransfer.items.add(file);
                  cameraInput.files = dataTransfer.files;
                  console.log('[CAPTURE] File input updated with captured image');
                } catch (e) {
                  debugLog('Note: Could not set cameraInput.files (this is OK)', 'info');
                }
              }
              
              // Show preview if element exists
              if (preview) {
                preview.src = canvas.toDataURL('image/jpeg');
                preview.style.display = 'block';
              } else {
                console.warn('[CAPTURE] Preview element not found, but image captured successfully');
              }
              
              // Hide upload prompt
              const uploadPrompt = document.getElementById('imageUploadPrompt');
              if (uploadPrompt) {
                uploadPrompt.style.display = 'none';
              }
            }, 'image/jpeg', 0.95);
          }
          
          async function startSession() {
            const goal = document.getElementById('languageGoalInput').value.trim();
            if (!goal) {
              alert('Please enter a goal');
              return;
            }
            
            // Require image before starting - check both file input and currentImageFile
            const startupInput = document.getElementById('startupCameraInput');
            const hasFileInput = startupInput && startupInput.files && startupInput.files[0];
            const hasCurrentImage = currentImageFile;
            
            if (!hasFileInput && !hasCurrentImage) {
              const errorMsg = document.getElementById('startupImageRequired');
              if (errorMsg) {
                errorMsg.style.display = 'block';
              }
              return;
            }
            
            // Ensure currentImageFile is set from file input if it exists
            if (hasFileInput && !hasCurrentImage) {
              currentImageFile = startupInput.files[0];
            }
            
            // Stop startup camera stream if it was running
            if (startupStream) {
              startupStream.getTracks().forEach(track => track.stop());
              startupStream = null;
            }
            
            currentLanguageGoal = goal;
            sessionStartTime = new Date();
            document.getElementById('startupSection').classList.add('hidden');
            document.getElementById('mainSection').classList.remove('hidden');
            document.getElementById('overallGoalDisplay').textContent = 'Task: ' + goal;
            
            // Auto-start main camera if live preview is enabled
            if (SHOW_LIVE_PREVIEW_FLAG) {
              debugLog('Auto-starting main camera (live preview enabled)', 'info');
              try {
                await requestMainCameraAccess();
              } catch (error) {
                debugLog('Auto-start main camera failed: ' + error.message, 'error');
                // Don't show error to user - they can still click the button
              }
            }
            
            // Copy startup image to main camera input and display it under "Current State"
            const cameraInput = document.getElementById('cameraInput');
            if (cameraInput && currentImageFile) {
              try {
              const dataTransfer = new DataTransfer();
                dataTransfer.items.add(currentImageFile);
                cameraInput.files = dataTransfer.files;
              } catch (e) {
                debugLog('Note: Could not set cameraInput.files (this is OK)', 'info');
              }
              
              // Display the image in the main section's preview
              const mainPreview = document.getElementById('imagePreview');
              if (mainPreview && currentImageFile) {
                const reader = new FileReader();
                reader.onload = function(e) {
                  mainPreview.src = e.target.result;
                  mainPreview.style.display = 'block';
                };
                reader.readAsDataURL(currentImageFile);
              }
            }
            
            // Start planning with the initial image
            observeAndPlan();
          }
          
          function previewImageStartup(input) {
            if (input.files && input.files[0]) {
              currentImageFile = input.files[0];
              const reader = new FileReader();
              reader.onload = function(e) {
                const preview = document.getElementById('startupImagePreview');
                preview.src = e.target.result;
                preview.style.display = 'block';
                
                // Enable the Start button once image is uploaded
                const startBtn = document.getElementById('startSessionBtn');
                if (startBtn) {
                  startBtn.disabled = false;
                }
                
                // Hide the error message if it was showing
                const errorMsg = document.getElementById('startupImageRequired');
                if (errorMsg) {
                  errorMsg.style.display = 'none';
                }
              };
              reader.readAsDataURL(input.files[0]);
            } else {
              // Disable button if image is removed
              const startBtn = document.getElementById('startSessionBtn');
              if (startBtn) {
                startBtn.disabled = true;
              }
              currentImageFile = null;
            }
          }
          
          function previewImage(input) {
            if (input.files && input.files[0]) {
              const newFile = input.files[0];
              currentImageFile = newFile;
              
              const reader = new FileReader();
              reader.onload = function(e) {
                const preview = document.getElementById('imagePreview');
                preview.src = e.target.result;
                preview.style.display = 'block';
                
                // Hide upload prompt when image is uploaded
                const uploadPrompt = document.getElementById('imageUploadPrompt');
                if (uploadPrompt) {
                  uploadPrompt.style.display = 'none';
                }
              };
              reader.readAsDataURL(newFile);
              
              // Don't auto-plan - user must explicitly click buttons
            }
          }
          
          
          async function observeAndPlan() {
            if (!currentImageFile) {
              showStatus('Please capture an image first', 'error');
              return;
            }
            
            // Disable capture button while planning
            const captureBtn = document.getElementById('captureBtn');
            if (captureBtn) {
              captureBtn.disabled = true;
              captureBtn.style.opacity = '0.5';
            }
            
            showStatus('Observing current state...', 'loading');
            
            try {
              // Always observe first to add the image to history
              const observeFormData = new FormData();
              observeFormData.append('image', currentImageFile);
              
              const observeController = new AbortController();
              const observeTimeout = setTimeout(() => observeController.abort(), 30000); // 30 second timeout
              const observeResponse = await fetch('/observe', {
                method: 'POST',
                body: observeFormData,
                signal: observeController.signal
              });
              clearTimeout(observeTimeout);
              
              if (!observeResponse.ok) {
                const errorText = await observeResponse.text();
                // On first call, observe may fail if no action to record - that's OK
                if (errorText.includes('No proposed action') && currentAction === null) {
                  console.log('First observation recorded (no action to record yet)');
                } else {
                  throw new Error('Observe failed: ' + errorText);
                }
              }
              
              // Then plan to get next action
              showStatus('Planning next action (this may take 30-90 seconds)...', 'loading');
              
              const planFormData = new FormData();
              planFormData.append('language_goal', currentLanguageGoal);
              
              const planController = new AbortController();
              const planTimeout = setTimeout(() => planController.abort(), 180000); // 3 minute timeout for planning (increased)
              const planResponse = await fetch('/plan', {
                method: 'POST',
                body: planFormData,
                signal: planController.signal
              });
              clearTimeout(planTimeout);
              
              if (!planResponse.ok) {
                throw new Error('Plan failed: ' + await planResponse.text());
              }
              
              const planData = await planResponse.json();
              
              if (planData.status === 'no_action') {
                showStatus('No action generated. Goal may be complete!', 'error');
                return;
              }
              
              // Display action
              currentAction = planData.action;
              isInfoGathering = planData.is_info_gathering || false;
              document.getElementById('actionNameDisplay').textContent = planData.action_name;
              document.getElementById('actionSection').classList.remove('hidden');
              document.getElementById('rejectInputSection').classList.add('hidden');
              
              // Show appropriate buttons based on action type
              if (isInfoGathering) {
                document.getElementById('regularActionButtons').classList.add('hidden');
                document.getElementById('infoGatheringButtons').classList.remove('hidden');
              } else {
                document.getElementById('regularActionButtons').classList.remove('hidden');
                document.getElementById('infoGatheringButtons').classList.add('hidden');
              }
              
              // Enable capture button now that action is shown
              const captureBtn = document.getElementById('captureBtn');
              if (captureBtn) {
                captureBtn.disabled = false;
                captureBtn.style.opacity = '1';
              }
              
              showStatus('', '');
              
            } catch (error) {
              showStatus('Error: ' + error.message, 'error');
              // Re-enable capture button on error
              const captureBtn = document.getElementById('captureBtn');
              if (captureBtn) {
                captureBtn.disabled = false;
                captureBtn.style.opacity = '1';
              }
            }
          }
          
          async function performAction() {
            console.log('[PERFORM ACTION] Starting performAction()');
            // For "Complete Action", require a NEW photo upload
            // Check both file input and currentImageFile
            const cameraInput = document.getElementById('cameraInput');
            let newImageFile = null;
            
            // Try to get image from file input first
            if (cameraInput && cameraInput.files && cameraInput.files[0]) {
              newImageFile = cameraInput.files[0];
              console.log('[PERFORM ACTION] Using image from file input:', newImageFile.name);
            } else if (currentImageFile) {
              // Fallback to currentImageFile if file input doesn't have a file
              newImageFile = currentImageFile;
              console.log('[PERFORM ACTION] Using currentImageFile:', newImageFile.name, 'size:', newImageFile.size);
            } else {
              console.error('[PERFORM ACTION] No image available!');
              showStatus('Please capture a new image after performing the action', 'error');
              return;
            }
            
            // Check if this is a new photo (different from last used)
            // For live captures, filename includes timestamp, so just compare names
            // For file uploads, compare name, size, and lastModified
            let isNewImage = true;
            if (lastUsedImageFile) {
              // If names match exactly (including timestamp), it's the same image
              if (newImageFile.name === lastUsedImageFile.name) {
                // For files with timestamps in name, different timestamp = different image
                // For regular uploads, check size and lastModified
                if (newImageFile.name.includes('-') && lastUsedImageFile.name.includes('-')) {
                  // Has timestamp, compare names (already done above - names match means same image)
                  isNewImage = false;
                } else {
                  // No timestamp, compare size and lastModified
                  if (newImageFile.size === lastUsedImageFile.size &&
                newImageFile.lastModified === lastUsedImageFile.lastModified) {
                    isNewImage = false;
                  }
                }
              }
            }
            
            if (!isNewImage) {
              showStatus('Please capture a NEW image. The current image was already used for this action.', 'error');
              return;
            }
            
            // Update currentImageFile with the new photo
            currentImageFile = newImageFile;
            console.log('[PERFORM ACTION] Using image:', currentImageFile.name, 'size:', currentImageFile.size, 'bytes');
            
            showStatus('Recording action completion...', 'loading');
            
            try {
              // Step 6: Observe (action performed) with NEW photo
              console.log('[PERFORM ACTION] Sending image to /observe endpoint');
              const observeFormData = new FormData();
              observeFormData.append('image', currentImageFile);
              
              const observeController = new AbortController();
              const observeTimeout = setTimeout(() => observeController.abort(), 30000); // 30 second timeout
              const observeResponse = await fetch('/observe', {
                method: 'POST',
                body: observeFormData,
                signal: observeController.signal
              });
              clearTimeout(observeTimeout);
              
              if (!observeResponse.ok) {
                throw new Error('Observe failed: ' + await observeResponse.text());
              }
              
              // Plan next action
              // Disable capture button while planning
              const captureBtn = document.getElementById('captureBtn');
              if (captureBtn) {
                captureBtn.disabled = true;
                captureBtn.style.opacity = '0.5';
              }
              
              const planFormData = new FormData();
              planFormData.append('language_goal', currentLanguageGoal);
              
              showStatus('Planning next action (this may take 30-90 seconds)...', 'loading');
              
              const planController = new AbortController();
              const planTimeout = setTimeout(() => planController.abort(), 180000); // 3 minute timeout for planning (increased)
              const planResponse = await fetch('/plan', {
                method: 'POST',
                body: planFormData,
                signal: planController.signal
              });
              clearTimeout(planTimeout);
              
              if (!planResponse.ok) {
                throw new Error('Plan failed: ' + await planResponse.text());
              }
              
              const planData = await planResponse.json();
              
              if (planData.status === 'no_action') {
                showStatus('No more actions. Goal may be complete!', 'error');
                // Re-enable capture button if no action
                if (captureBtn) {
                  captureBtn.disabled = false;
                  captureBtn.style.opacity = '1';
                }
                return;
              }
              
              // Mark this image as used
              lastUsedImageFile = currentImageFile;
              
              // Update action display
              currentAction = planData.action;
              isInfoGathering = planData.is_info_gathering || false;
              document.getElementById('actionNameDisplay').textContent = planData.action_name;
              document.getElementById('rejectInputSection').classList.add('hidden');
              
              // Show appropriate buttons based on action type
              if (isInfoGathering) {
                document.getElementById('regularActionButtons').classList.add('hidden');
                document.getElementById('infoGatheringButtons').classList.remove('hidden');
              } else {
                document.getElementById('regularActionButtons').classList.remove('hidden');
                document.getElementById('infoGatheringButtons').classList.add('hidden');
              }
              
              // Enable capture button now that action is shown
              if (captureBtn) {
                captureBtn.disabled = false;
                captureBtn.style.opacity = '1';
              }
              
              // Don't clear photo - it stays displayed until user uploads a new one
              // Hide upload prompt since we have an image
              const uploadPrompt = document.getElementById('imageUploadPrompt');
              if (uploadPrompt) {
                uploadPrompt.style.display = 'none';
              }
              
              showStatus('Action recorded. Planning next action...', '');
              
            } catch (error) {
              showStatus('Error: ' + error.message, 'error');
              // Re-enable capture button on error
              const captureBtn = document.getElementById('captureBtn');
              if (captureBtn) {
                captureBtn.disabled = false;
                captureBtn.style.opacity = '1';
              }
            }
          }
          
          function showRejectInput() {
            document.getElementById('rejectInputSection').classList.remove('hidden');
          }
          
          async function performInfoGatheringAction(answer) {
            // For info gathering, use the SAME photo - no new upload needed
            if (!currentImageFile) {
              showStatus('Please capture an image first', 'error');
              return;
            }
            
            showStatus('Recording information gathering response...', 'loading');
            
            try {
              // Observe with info ground truth using the SAME photo
              const observeFormData = new FormData();
              observeFormData.append('image', currentImageFile);
              observeFormData.append('info_ground_truth', answer);
              
              const observeController = new AbortController();
              const observeTimeout = setTimeout(() => observeController.abort(), 30000);
              let observeResponse;
              try {
                observeResponse = await fetch('/observe', {
                  method: 'POST',
                  body: observeFormData,
                  signal: observeController.signal
                });
              } catch (fetchError) {
                clearTimeout(observeTimeout);
                if (fetchError.name === 'AbortError') {
                  throw new Error('Request timed out. Please try again.');
                } else if (fetchError.message && fetchError.message.includes('Failed to fetch')) {
                  throw new Error('Network error: Could not reach server. Please check your connection and try again.');
                } else {
                  throw new Error('Observe request failed: ' + fetchError.message);
                }
              }
              clearTimeout(observeTimeout);
              
              if (!observeResponse.ok) {
                const errorText = await observeResponse.text();
                throw new Error('Observe failed: ' + errorText);
              }
              
              // Plan next action
              // Disable capture button while planning
              const captureBtn = document.getElementById('captureBtn');
              if (captureBtn) {
                captureBtn.disabled = true;
                captureBtn.style.opacity = '0.5';
              }
              
              const planFormData = new FormData();
              planFormData.append('language_goal', currentLanguageGoal);
              
              showStatus('Planning next action (this may take 30-90 seconds)...', 'loading');
              
              const planController = new AbortController();
              const planTimeout = setTimeout(() => planController.abort(), 180000);
              let planResponse;
              try {
                planResponse = await fetch('/plan', {
                  method: 'POST',
                  body: planFormData,
                  signal: planController.signal
                });
              } catch (fetchError) {
                clearTimeout(planTimeout);
                if (fetchError.name === 'AbortError') {
                  throw new Error('Request timed out. Planning may take longer than expected. Please try again.');
                } else if (fetchError.message.includes('Failed to fetch')) {
                  throw new Error('Network error: Could not reach server. Please check your connection and try again.');
                } else {
                  throw new Error('Plan request failed: ' + fetchError.message);
                }
              }
              clearTimeout(planTimeout);
              
              if (!planResponse.ok) {
                const errorText = await planResponse.text();
                throw new Error('Plan failed: ' + errorText);
              }
              
              const planData = await planResponse.json();
              
              if (planData.status === 'no_action') {
                showStatus('No more actions. Goal may be complete!', 'error');
                // Re-enable capture button if no action
                if (captureBtn) {
                  captureBtn.disabled = false;
                  captureBtn.style.opacity = '1';
                }
                return;
              }
              
              // Mark this image as used
              lastUsedImageFile = currentImageFile;
              
              // Update action display
              currentAction = planData.action;
              isInfoGathering = planData.is_info_gathering || false;
              document.getElementById('actionNameDisplay').textContent = planData.action_name;
              
              // Show appropriate buttons based on action type
              if (isInfoGathering) {
                document.getElementById('regularActionButtons').classList.add('hidden');
                document.getElementById('infoGatheringButtons').classList.remove('hidden');
              } else {
                document.getElementById('regularActionButtons').classList.remove('hidden');
                document.getElementById('infoGatheringButtons').classList.add('hidden');
              }
              
              // Enable capture button now that action is shown
              if (captureBtn) {
                captureBtn.disabled = false;
                captureBtn.style.opacity = '1';
              }
              
              // Keep the SAME photo visible - info gathering uses same photo, no new upload needed
              // Photo remains displayed so user knows they don't need to upload a new one
              const uploadPrompt = document.getElementById('imageUploadPrompt');
              if (uploadPrompt) {
                uploadPrompt.style.display = 'none';
              }
              
              showStatus('', ''); // Clear status after action is displayed
              
            } catch (error) {
              showStatus('Error: ' + error.message, 'error');
              // Re-enable capture button on error
              const captureBtn = document.getElementById('captureBtn');
              if (captureBtn) {
                captureBtn.disabled = false;
                captureBtn.style.opacity = '1';
              }
            }
          }
          
          async function rejectAction() {
            const intervention = document.getElementById('interventionInput').value.trim();
            if (!intervention) {
              alert('Please provide a reason for rejection');
              return;
            }
            
            if (!currentImageFile) {
              showStatus('Please capture current image', 'error');
              return;
            }
            
            showStatus('Processing rejection...', 'loading');
            
            try {
              // Step 5: Observe with intervention
              const observeFormData = new FormData();
              observeFormData.append('image', currentImageFile);
              observeFormData.append('intervention', intervention);
              
              const observeController = new AbortController();
              const observeTimeout = setTimeout(() => observeController.abort(), 30000); // 30 second timeout
              const observeResponse = await fetch('/observe', {
                method: 'POST',
                body: observeFormData,
                signal: observeController.signal
              });
              clearTimeout(observeTimeout);
              
              if (!observeResponse.ok) {
                throw new Error('Observe failed: ' + await observeResponse.text());
              }
              
              // Plan with intervention - include user's reason
              const planFormData = new FormData();
              planFormData.append('language_goal', currentLanguageGoal);
              // Send intervention as JSON: [is_intervention, message]
              const interventionJson = JSON.stringify([true, `The previous action was infeasible. ${intervention}`]);
              planFormData.append('intervention', interventionJson);
              
              showStatus('Planning alternative action (this may take 30-90 seconds)...', 'loading');
              
              const planController = new AbortController();
              const planTimeout = setTimeout(() => planController.abort(), 180000); // 3 minute timeout for planning (increased)
              const planResponse = await fetch('/plan', {
                method: 'POST',
                body: planFormData,
                signal: planController.signal
              });
              clearTimeout(planTimeout);
              
              if (!planResponse.ok) {
                throw new Error('Plan failed: ' + await planResponse.text());
              }
              
              const planData = await planResponse.json();
              
              if (planData.status === 'no_action') {
                showStatus('No alternative action generated.', 'error');
                return;
              }
              
              // Mark this image as used
              lastUsedImageFile = currentImageFile;
              
              // Update action display
              currentAction = planData.action;
              isInfoGathering = planData.is_info_gathering || false;
              document.getElementById('actionNameDisplay').textContent = planData.action_name;
              document.getElementById('rejectInputSection').classList.add('hidden');
              document.getElementById('interventionInput').value = '';
              
              // Show appropriate buttons based on action type
              if (isInfoGathering) {
                document.getElementById('regularActionButtons').classList.add('hidden');
                document.getElementById('infoGatheringButtons').classList.remove('hidden');
              } else {
                document.getElementById('regularActionButtons').classList.remove('hidden');
                document.getElementById('infoGatheringButtons').classList.add('hidden');
              }
              
              // Don't clear photo - it stays displayed (reject uses same photo)
              // Hide upload prompt since we have an image
              const uploadPrompt = document.getElementById('imageUploadPrompt');
              if (uploadPrompt) {
                uploadPrompt.style.display = 'none';
              }
              
              showStatus('Action rejected. New action generated on same photo.', '');
              
            } catch (error) {
              if (error.name === 'AbortError' || error.name === 'TimeoutError') {
                showStatus('Request timed out. Planning may take longer than expected. Please try again.', 'error');
              } else if (error.message.includes('Failed to fetch')) {
                showStatus('Network error: Could not reach server. Please check your connection and try again.', 'error');
              } else {
                showStatus('Error: ' + error.message, 'error');
              }
              console.error('Error details:', error);
            }
          }
          
          async function completeOverallGoal() {
            if (!confirm('Mark the overall goal as complete?')) {
              return;
            }
            
            const endTime = new Date();
            const duration = Math.round((endTime - sessionStartTime) / 1000);
            const minutes = Math.floor(duration / 60);
            const seconds = duration % 60;
            
            // Get session info
            const statusResponse = await fetch('/status');
            const statusData = await statusResponse.json();
            
            // Show statistics
            document.getElementById('mainSection').classList.add('hidden');
            document.getElementById('statsSection').classList.remove('hidden');
            document.getElementById('statsGoal').textContent = currentLanguageGoal;
            document.getElementById('statsTime').textContent = `${minutes}m ${seconds}s`;
            document.getElementById('statsSession').textContent = statusData.session_dir || 'N/A';
          }
          
          function resetToStart() {
            // Reset state variables
            currentLanguageGoal = '';
            sessionStartTime = null;
            currentImageFile = null;
            lastUsedImageFile = null;
            currentAction = null;
            isInfoGathering = false;
            
            // Stop camera streams
            if (startupStream) {
              startupStream.getTracks().forEach(track => track.stop());
              startupStream = null;
            }
            if (cameraStream) {
              cameraStream.getTracks().forEach(track => track.stop());
              cameraStream = null;
            }
            
            // Stop camera streams
            if (startupStream) {
              startupStream.getTracks().forEach(track => track.stop());
              startupStream = null;
            }
            if (cameraStream) {
              cameraStream.getTracks().forEach(track => track.stop());
              cameraStream = null;
            }
            
            // Clear inputs
            const languageGoalInput = document.getElementById('languageGoalInput');
            if (languageGoalInput) languageGoalInput.value = '';
            
            const startupCameraInput = document.getElementById('startupCameraInput');
            if (startupCameraInput) startupCameraInput.value = '';
            
            const cameraInput = document.getElementById('cameraInput');
            if (cameraInput) cameraInput.value = '';
            
            const interventionInput = document.getElementById('interventionInput');
            if (interventionInput) interventionInput.value = '';
            
            // Clear previews
            const startupImagePreview = document.getElementById('startupImagePreview');
            if (startupImagePreview) {
              startupImagePreview.src = '';
              startupImagePreview.style.display = 'none';
            }
            
            const imagePreview = document.getElementById('imagePreview');
            if (imagePreview) {
              imagePreview.src = '';
              imagePreview.style.display = 'none';
            }
            
            // Stop and clear video elements
            const startupVideo = document.getElementById('startupVideo');
            if (startupVideo) {
              if (startupVideo.srcObject) {
                startupVideo.srcObject.getTracks().forEach(track => track.stop());
              }
              startupVideo.srcObject = null;
              startupVideo.style.display = 'none';
            }
            
            const cameraVideo = document.getElementById('cameraVideo');
            if (cameraVideo) {
              if (cameraVideo.srcObject) {
                cameraVideo.srcObject.getTracks().forEach(track => track.stop());
              }
              cameraVideo.srcObject = null;
              cameraVideo.style.display = 'none';
            }
            
            // Clear displays
            const overallGoalDisplay = document.getElementById('overallGoalDisplay');
            if (overallGoalDisplay) overallGoalDisplay.textContent = '';
            
            const actionNameDisplay = document.getElementById('actionNameDisplay');
            if (actionNameDisplay) actionNameDisplay.textContent = '';
            
            showStatus('', ''); // Clear status display
            
            // Hide/show sections
            document.getElementById('statsSection').classList.add('hidden');
            document.getElementById('mainSection').classList.add('hidden');
            document.getElementById('startupSection').classList.remove('hidden');
            
            // Hide action and reject sections if they exist
            const actionSection = document.getElementById('actionSection');
            if (actionSection) actionSection.classList.add('hidden');
            
            const rejectInputSection = document.getElementById('rejectInputSection');
            if (rejectInputSection) rejectInputSection.classList.add('hidden');
            
            // Reset button visibility
            const regularActionButtons = document.getElementById('regularActionButtons');
            if (regularActionButtons) regularActionButtons.classList.remove('hidden');
            
            const infoGatheringButtons = document.getElementById('infoGatheringButtons');
            if (infoGatheringButtons) infoGatheringButtons.classList.add('hidden');
            
            // Reset startup camera UI elements
            const startupVideo = document.getElementById('startupVideo');
            const startupCameraLoading = document.getElementById('startupCameraLoading');
            const startupCaptureBtn = document.getElementById('startupCaptureBtn');
            
            if (startupVideo) {
              startupVideo.style.display = 'none';
            }
            if (startupCameraLoading) {
              startupCameraLoading.style.display = 'block';
            }
            if (startupCaptureBtn) {
              startupCaptureBtn.disabled = true;
            }
            
            // Auto-restart startup camera if live preview is enabled
            if (SHOW_LIVE_PREVIEW_FLAG) {
              debugLog('Auto-restarting startup camera after reset', 'info');
              // Small delay to ensure UI is ready
              setTimeout(async () => {
                try {
                  await requestCameraAccess();
                } catch (error) {
                  debugLog('Auto-restart camera failed: ' + error.message, 'error');
                  // Don't show error to user - they can still click the button
                }
              }, 100);
            }
          }
          
          function showStatus(message, type) {
            const statusDiv = document.getElementById('statusDisplay');
            if (!message) {
              statusDiv.innerHTML = '';
              statusDiv.className = '';
              return;
            }
            
            if (type === 'error') {
              statusDiv.innerHTML = '<div class="error">' + message + '</div>';
              statusDiv.className = '';
            } else if (type === 'loading') {
              statusDiv.innerHTML = '<div class="loading">' + message + '</div>';
              statusDiv.className = '';
            } else {
              statusDiv.innerHTML = '<div>' + message + '</div>';
              statusDiv.className = '';
            }
          }
        </script>
        </div>
      </body>
    </html>
    """
    return HTMLResponse(html)


@app.post("/observe")
async def observe(
    image: UploadFile = File(...),
    info_ground_truth: Optional[str] = Form(None),
    intervention: Optional[str] = Form(None),
):
    """
    Observe endpoint: Update backend with new image observation.
    
    Args:
        image: Image file
        info_ground_truth: Optional "yes" or "no" for info-gathering actions
        intervention: Optional intervention message (JSON string: [is_intervention, message])
    """
    if backend is None:
        raise HTTPException(status_code=503, detail="Backend not initialized")
    
    try:
        # Read and convert image
        image_bytes = await image.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Resize image if larger than MAX_IMAGE_SIZE to reduce vision tokens
        # This helps reduce inference time by decreasing the number of vision tokens
        # Qwen3-VL encodes images into vision tokens (~4-5 tokens per patch)
        # A 1024x1024 image produces ~4,000-5,000 tokens vs ~16,000+ for high-res iPhone images
        if MAX_IMAGE_SIZE > 0:
            original_size = img.size
            if max(original_size) > MAX_IMAGE_SIZE:
                # Calculate new size maintaining aspect ratio
                ratio = MAX_IMAGE_SIZE / max(original_size)
                new_size = (int(original_size[0] * ratio), int(original_size[1] * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
                print(f"[SERVER] Resized image from {original_size} to {new_size} (max dimension: {MAX_IMAGE_SIZE})")
            else:
                print(f"[SERVER] Image size {original_size} is within limit (max: {MAX_IMAGE_SIZE})")
        
        img_array = np.array(img)
        
        # Parse intervention if provided
        intervention_list = None
        if intervention:
            try:
                intervention_list = json.loads(intervention)
            except:
                # If not JSON, treat as message with is_intervention=True
                intervention_list = [True, intervention]
        
        # Call backend observe
        # For first observation, backend may fail if no action proposed yet
        # In that case, we just add the observation without recording an action
        try:
            result = backend.observe(
                image_observation=img_array,
                info_ground_truth=info_ground_truth,
                intervention=intervention_list,
            )
        except ValueError as e:
            error_msg = str(e)
            # If it's the "No proposed action" error on first observation, that's OK
            # We'll just add the observation to history without recording an action
            if "No proposed action" in error_msg and backend.last_proposed_action is None:
                # Manually add observation to history buffer (first observation)
                import time
                timestamp = time.time()
                backend.planner.history_buffer.create_and_add_observation_low(
                    data={"rgb": img_array}, timestamp=timestamp
                )
                result = None
            else:
                raise
        
        return JSONResponse({
            "status": "success",
            "action_recorded": result,
            "message": "Observation recorded successfully" if result else "Initial observation recorded (no action to record yet)"
        })
    except Exception as e:
        import traceback
        error_msg = str(e)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error in observe: {error_msg}")


@app.post("/plan")
async def plan(
    language_goal: str = Form(...),
    intervention: Optional[str] = Form(None),
):
    """
    Plan endpoint: Generate next action given language goal.
    
    Args:
        language_goal: Natural language goal description
        intervention: Optional intervention message (JSON string: [is_intervention, message])
    """
    if backend is None:
        raise HTTPException(status_code=503, detail="Backend not initialized")
    
    try:
        # Parse intervention if provided
        intervention_list = None
        if intervention:
            try:
                intervention_list = json.loads(intervention)
            except:
                # If not JSON, treat as message with is_intervention=True
                intervention_list = [True, intervention]
        
        # Call backend plan
        action = backend.plan(
            language_goal=language_goal,
            intervention=intervention_list,
        )
        
        if action is None:
            return JSONResponse({
                "status": "no_action",
                "action": None,
                "message": "No action generated"
            })
        
        # Check if action is info gathering
        action_name = action.get("action_name", "")
        info_keywords = ("inspect", "check")
        is_info_gathering = any(k in action_name.lower() for k in info_keywords)
        
        return JSONResponse({
            "status": "success",
            "action": action,
            "action_name": action_name,
            "precondition": action.get("precondition", []),
            "effect": action.get("effect", []),
            "is_info_gathering": is_info_gathering,
        })
    except Exception as e:
        import traceback
        error_msg = str(e)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error in plan: {error_msg}")


@app.get("/status")
async def status():
    """Get backend status."""
    return JSONResponse({
        "initialized": backend is not None,
        "planner_type": backend.planner_type if backend else None,
        "session_dir": backend.session_dir if backend else None,
    })


if __name__ == "__main__":
    import uvicorn
    
    parser = argparse.ArgumentParser(description='PAW Online Planning Server')
    parser.add_argument('--static', action='store_true', default=True, help='Show static file input capture (default: True)')
    parser.add_argument('--no-static', dest='static', action='store_false', help='Hide static file input capture')
    parser.add_argument('--live', action='store_true', default=True, help='Show live camera preview (default: True)')
    parser.add_argument('--no-live', dest='live', action='store_false', help='Hide live camera preview')
    parser.add_argument('--debug', action='store_true', default=True, help='Show debug info button (default: True)')
    parser.add_argument('--no-debug', dest='debug', action='store_false', help='Hide debug info button')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8001, help='Port to bind to (default: 8001)')
    parser.add_argument('--ssl-keyfile', type=str, help='SSL key file path')
    parser.add_argument('--ssl-certfile', type=str, help='SSL certificate file path')
    parser.add_argument('--planner-type', type=str, default='baseline', choices=['baseline', 'intuitiveplanning'], help='Planner type: baseline or intuitiveplanning (default: baseline)')
    parser.add_argument('--max-image-size', type=int, default=1024, help='Maximum image dimension (width or height) for resizing. Set to 0 to disable resizing. Default: 1024 (reduces vision tokens from ~16k to ~4-5k)')
    
    args = parser.parse_args()
    
    import sys
    this_module = sys.modules[__name__]
    this_module.SHOW_STATIC_CAPTURE = args.static
    this_module.SHOW_LIVE_PREVIEW = args.live
    this_module.SHOW_DEBUG_INFO = args.debug
    this_module.PLANNER_TYPE = args.planner_type
    this_module.MAX_IMAGE_SIZE = args.max_image_size
    
    uvicorn_kwargs = {
        'app': app,
        'host': args.host,
        'port': args.port,
    }
    
    if args.ssl_keyfile and args.ssl_certfile:
        uvicorn_kwargs['ssl_keyfile'] = args.ssl_keyfile
        uvicorn_kwargs['ssl_certfile'] = args.ssl_certfile
    
    print(f"[SERVER] UI Flags: static={SHOW_STATIC_CAPTURE}, live={SHOW_LIVE_PREVIEW}, debug={SHOW_DEBUG_INFO}")
    print(f"[SERVER] Planner Type: {PLANNER_TYPE}")
    print(f"[SERVER] Max Image Size: {MAX_IMAGE_SIZE}px {'(resizing enabled)' if MAX_IMAGE_SIZE > 0 else '(resizing disabled)'}")
    uvicorn.run(**uvicorn_kwargs)
