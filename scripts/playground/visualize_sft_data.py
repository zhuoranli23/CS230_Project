#!/usr/bin/env python3
"""
Visualization script for VLM task planner SFT (Supervised Fine-Tuning) data.

This script generates an interactive HTML visualization for SFT training data,
allowing easy exploration of training examples.

Usage:
    python visualize_sft_data.py --sft_data_dir /path/to/sft_data_folder
"""

import os
import argparse
import json
import base64
from pathlib import Path
from typing import Dict, List, Any


def encode_image_to_base64(image_path: str) -> str:
    """Encode an image file to base64 string for embedding in HTML."""
    try:
        with open(image_path, 'rb') as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error encoding image {image_path}: {e}")
        return ""


def load_text_file(file_path: str) -> str:
    """Load a text file and return its contents."""
    try:
        with open(file_path, 'r') as f:
            return f.read()
    except Exception as e:
        return f"Error loading file: {e}"


def load_json_file(file_path: str) -> Any:
    """Load a JSON file and return its contents."""
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        return {"error": f"Error loading JSON: {e}"}


def format_json_html(data: Any) -> str:
    """Format JSON data as pretty-printed HTML."""
    try:
        json_str = json.dumps(data, indent=2)
        # Escape HTML special characters
        json_str = json_str.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        return f'<pre class="json-content">{json_str}</pre>'
    except Exception as e:
        return f'<pre class="error">Error formatting JSON: {e}</pre>'


def load_sft_data(sft_data_dir: str) -> Dict[str, Any]:
    """Load all SFT training data from the SFT data directory."""
    
    sft_data = {
        "video_folders": []
    }
    
    if not os.path.exists(sft_data_dir):
        return sft_data
    
    # Find all video data folders (sft_data_from_video_*)
    video_folders = sorted([d for d in os.listdir(sft_data_dir)
                           if os.path.isdir(os.path.join(sft_data_dir, d))])
    
    for video_folder in video_folders:
        video_folder_path = os.path.join(sft_data_dir, video_folder)
        
        video_data = {
            "name": video_folder,
            "examples": []
        }
        
        # Find all SFT example folders (plan_step_X_to_plan_step_Y)
        example_folders = sorted([d for d in os.listdir(video_folder_path)
                                 if os.path.isdir(os.path.join(video_folder_path, d)) and
                                 "plan_step_" in d and "_to_plan_step_" in d])
        
        for example_folder in example_folders:
            example_path = os.path.join(video_folder_path, example_folder)
            
            example_data = {
                "name": example_folder,
                "img_current_observation": None,
                "belief_state": None,
                "action_history": None,
                "goal": None,
                "state_action_sequence": None
            }
            
            # Load image
            img_path = os.path.join(example_path, "img_current_observation.png")
            if os.path.exists(img_path):
                example_data["img_current_observation"] = encode_image_to_base64(img_path)
            
            # Load JSON files
            for json_file in ["belief_state.json", "action_history.json", 
                            "goal.json", "state_action_sequence.json"]:
                file_path = os.path.join(example_path, json_file)
                if os.path.exists(file_path):
                    key = json_file.replace(".json", "")
                    example_data[key] = load_json_file(file_path)
            
            video_data["examples"].append(example_data)
        
        sft_data["video_folders"].append(video_data)
    
    return sft_data


def generate_html_visualization(sft_data_dir: str, not_visualize: List[str] = None):
    """Generate HTML visualization for SFT training data."""
    
    if not_visualize is None:
        not_visualize = []
    
    sft_data_folder_name = os.path.basename(sft_data_dir.rstrip('/'))
    
    # Load SFT data
    sft_data = load_sft_data(sft_data_dir)
    
    # Count total examples
    total_examples = sum(len(video_folder["examples"]) for video_folder in sft_data["video_folders"])
    
    # Generate video folder sections
    video_sections_html = ""
    for video_folder in sft_data["video_folders"]:
        video_sections_html += generate_video_section(video_folder, not_visualize)
    
    # Generate HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SFT Data Generation for Planner Fine-tuning: {sft_data_folder_name}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            background-color: #f5f5f5;
            padding: 20px;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        
        h1 {{
            color: #2c3e50;
            margin-bottom: 30px;
            text-align: center;
            font-size: 2em;
            border-bottom: 3px solid #3498db;
            padding-bottom: 15px;
        }}
        
        .control-button {{
            display: inline-block;
            padding: 10px 20px;
            margin: 10px auto;
            background-color: #3498db;
            color: white;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 600;
            transition: background-color 0.3s;
            text-align: center;
        }}
        
        .control-button:hover {{
            background-color: #2980b9;
        }}
        
        .button-container {{
            text-align: center;
            margin-bottom: 30px;
        }}
        
        .stats-section {{
            background-color: #e3f2fd;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 30px;
            border-left: 4px solid #2196f3;
            text-align: center;
        }}
        
        .stats-section h2 {{
            color: #1976d2;
            margin-bottom: 15px;
            font-size: 1.5em;
        }}
        
        .stat-item {{
            display: inline-block;
            margin: 10px 20px;
            font-size: 1.1em;
        }}
        
        .stat-value {{
            font-weight: 700;
            color: #1976d2;
            font-size: 1.3em;
        }}
        
        .section-bar {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 20px;
            cursor: pointer;
            border-radius: 5px;
            margin: 20px 0;
            font-size: 1.3em;
            font-weight: 600;
            display: flex;
            justify-content: space-between;
            align-items: center;
            transition: all 0.3s;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        
        .section-bar:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 10px rgba(0,0,0,0.15);
        }}
        
        .section-bar::after {{
            content: '▼';
            font-size: 0.8em;
            transition: transform 0.3s;
        }}
        
        .section-bar.collapsed::after {{
            transform: rotate(-90deg);
        }}
        
        .subsection-bar {{
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 12px 18px;
            cursor: pointer;
            border-radius: 5px;
            margin: 15px 0;
            font-size: 1.1em;
            font-weight: 600;
            display: flex;
            justify-content: space-between;
            align-items: center;
            transition: all 0.3s;
        }}
        
        .subsection-bar:hover {{
            transform: translateX(5px);
        }}
        
        .subsection-bar::after {{
            content: '▼';
            font-size: 0.8em;
            transition: transform 0.3s;
        }}
        
        .subsection-bar.collapsed::after {{
            transform: rotate(-90deg);
        }}
        
        .section-content {{
            padding: 20px;
            background-color: #fafafa;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        
        .subsection-content {{
            padding: 15px;
            background-color: white;
            border-radius: 5px;
            margin: 10px 0;
            border: 1px solid #e0e0e0;
        }}
        
        .hidden {{
            display: none;
        }}
        
        .block {{
            margin-bottom: 20px;
        }}
        
        .block-title {{
            font-weight: 600;
            color: #34495e;
            margin-bottom: 10px;
            font-size: 1.1em;
            border-bottom: 2px solid #ecf0f1;
            padding-bottom: 5px;
        }}
        
        .block-content {{
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 5px;
            border: 1px solid #dee2e6;
            max-height: 400px;
            overflow-y: auto;
        }}
        
        .image-container {{
            text-align: center;
            margin: 15px 0;
        }}
        
        .image-container img {{
            max-width: 70%;
            height: auto;
            border-radius: 5px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
        }}
        
        pre {{
            background-color: #2d2d2d;
            color: #f8f8f2;
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
            font-size: 0.9em;
            line-height: 1.4;
            white-space: pre-wrap;
            word-wrap: break-word;
        }}
        
        .json-content {{
            background-color: #282c34;
            color: #abb2bf;
        }}
        
        .error {{
            color: #e74c3c;
            background-color: #fadbd8;
        }}
        
        .data-example {{
            margin-bottom: 30px;
        }}
        
        /* Custom scrollbar styling */
        .block-content::-webkit-scrollbar,
        pre::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        
        .block-content::-webkit-scrollbar-track,
        pre::-webkit-scrollbar-track {{
            background: #f1f1f1;
            border-radius: 4px;
        }}
        
        .block-content::-webkit-scrollbar-thumb,
        pre::-webkit-scrollbar-thumb {{
            background: #888;
            border-radius: 4px;
        }}
        
        .block-content::-webkit-scrollbar-thumb:hover,
        pre::-webkit-scrollbar-thumb:hover {{
            background: #555;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>SFT Data Generation for Planner Fine-tuning: {sft_data_folder_name}</h1>
        
        <div class="button-container">
            <button class="control-button" onclick="toggleAll()">Expand All / Collapse All</button>
        </div>
        
        <div class="stats-section">
            <h2>Dataset Statistics</h2>
            <div>
                <span class="stat-item">
                    <span>Total Video Folders:</span>
                    <span class="stat-value">{len(sft_data['video_folders'])}</span>
                </span>
                <span class="stat-item">
                    <span>Total SFT Examples:</span>
                    <span class="stat-value">{total_examples}</span>
                </span>
            </div>
        </div>
        
        {video_sections_html}
    </div>
    
    <script>
        let allExpanded = false;
        
        function toggleSection(sectionId) {{
            const content = document.getElementById(sectionId);
            const bar = document.getElementById(sectionId + '_bar');
            
            if (content.classList.contains('hidden')) {{
                content.classList.remove('hidden');
                bar.classList.remove('collapsed');
            }} else {{
                content.classList.add('hidden');
                bar.classList.add('collapsed');
            }}
        }}
        
        function toggleAll() {{
            allExpanded = !allExpanded;
            
            const allContents = document.querySelectorAll('.section-content, .subsection-content');
            const allBars = document.querySelectorAll('.section-bar, .subsection-bar');
            
            allContents.forEach(content => {{
                if (allExpanded) {{
                    content.classList.remove('hidden');
                }} else {{
                    content.classList.add('hidden');
                }}
            }});
            
            allBars.forEach(bar => {{
                if (allExpanded) {{
                    bar.classList.remove('collapsed');
                }} else {{
                    bar.classList.add('collapsed');
                }}
            }});
        }}
        
        // Initialize all sections as collapsed
        document.addEventListener('DOMContentLoaded', function() {{
            const allContents = document.querySelectorAll('.section-content, .subsection-content');
            const allBars = document.querySelectorAll('.section-bar, .subsection-bar');
            
            allContents.forEach(content => content.classList.add('hidden'));
            allBars.forEach(bar => bar.classList.add('collapsed'));
        }});
    </script>
</body>
</html>"""
    
    # Write HTML file - always save to sft_data_dir/sft_data_visualization.html
    output_path = os.path.join(sft_data_dir, "sft_data_visualization.html")
    
    with open(output_path, 'w') as f:
        f.write(html_content)
    
    print(f"✅ Generated SFT data visualization: {output_path}")
    print(f"   Open in browser to view SFT training data")
    
    return output_path


def generate_video_section(video_folder: Dict[str, Any], not_visualize: List[str] = None) -> str:
    """Generate HTML for a video folder section."""
    
    if not_visualize is None:
        not_visualize = []
    
    video_name = video_folder["name"]
    section_id = f"video_{video_name}".replace("/", "_").replace(" ", "_")
    num_examples = len(video_folder["examples"])
    
    # Generate examples HTML
    examples_html = ""
    for example in video_folder["examples"]:
        examples_html += generate_example_html(example, video_name, not_visualize)
    
    return f"""
    <div class="section-bar" id="{section_id}_bar" onclick="toggleSection('{section_id}')">
        <span>{video_name} ({num_examples} examples)</span>
    </div>
    <div class="section-content" id="{section_id}">
        {examples_html}
    </div>
    """


def generate_example_html(example: Dict[str, Any], video_name: str, not_visualize: List[str] = None) -> str:
    """Generate HTML for a single SFT data example."""
    
    if not_visualize is None:
        not_visualize = []
    
    # Normalize not_visualize items to lowercase for case-insensitive matching
    not_visualize_normalized = [item.lower().strip() for item in not_visualize]
    
    def should_visualize(block_name: str) -> bool:
        """Check if a block should be visualized based on not_visualize list."""
        return block_name.lower() not in not_visualize_normalized
    
    example_name = example["name"]
    subsection_id = f"example_{video_name}_{example_name}".replace("/", "_").replace(" ", "_")
    
    # Generate blocks HTML
    blocks_html = ""
    
    # Image Observation
    if example["img_current_observation"] and should_visualize("image observation"):
        blocks_html += f"""
        <div class="block">
            <div class="block-title">Image Observation</div>
            <div class="image-container">
                <img src="data:image/png;base64,{example['img_current_observation']}" alt="Current Observation">
            </div>
        </div>
        """
    
    # Belief State
    if example["belief_state"] and should_visualize("belief state"):
        blocks_html += f"""
        <div class="block">
            <div class="block-title">Belief State</div>
            <div class="block-content">
                {format_json_html(example['belief_state'])}
            </div>
        </div>
        """
    
    # Goal
    if example["goal"] and should_visualize("goal"):
        blocks_html += f"""
        <div class="block">
            <div class="block-title">Goal</div>
            <div class="block-content">
                {format_json_html(example['goal'])}
            </div>
        </div>
        """
    
    # Action History
    if example["action_history"] and should_visualize("action history"):
        blocks_html += f"""
        <div class="block">
            <div class="block-title">Action History</div>
            <div class="block-content">
                {format_json_html(example['action_history'])}
            </div>
        </div>
        """
    
    # State Action Sequence (Ground Truth)
    if example["state_action_sequence"] and should_visualize("state action sequence"):
        blocks_html += f"""
        <div class="block">
            <div class="block-title">State Action Sequence (Ground Truth)</div>
            <div class="block-content">
                {format_json_html(example['state_action_sequence'])}
            </div>
        </div>
        """
    
    return f"""
    <div class="data-example">
        <div class="subsection-bar" id="{subsection_id}_bar" onclick="toggleSection('{subsection_id}')">
            <span>{example_name}</span>
        </div>
        <div class="subsection-content" id="{subsection_id}">
            {blocks_html}
        </div>
    </div>
    """


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize SFT training data for VLM task planner")
    parser.add_argument(
        "--sft_data_dir",
        type=str,
        default=None,
        help="Path to a single SFT data directory"
    )
    parser.add_argument(
        "--sft_data_base_dir",
        type=str,
        default=None,
        help="Path to a base directory containing multiple SFT data directories (will visualize all)"
    )
    parser.add_argument(
        "--not_visualize",
        type=str,
        nargs='+',
        default=[],
        help="List of blocks to exclude from visualization (e.g., 'belief state' 'action history')"
    )
    
    args = parser.parse_args()
    
    if args.sft_data_dir and args.sft_data_base_dir:
        raise ValueError("Cannot specify both --sft_data_dir and --sft_data_base_dir. Please use only one.")
    
    if not args.sft_data_dir and not args.sft_data_base_dir:
        raise ValueError("Must specify either --sft_data_dir or --sft_data_base_dir")
    
    if args.sft_data_dir:
        if not os.path.exists(args.sft_data_dir):
            raise ValueError(f"SFT data directory does not exist: {args.sft_data_dir}")
        
        print(f"Generating visualization for single SFT data directory: {args.sft_data_dir}")
        if args.not_visualize:
            print(f"Excluding blocks: {args.not_visualize}")
        
        generate_html_visualization(args.sft_data_dir, args.not_visualize)
    
    elif args.sft_data_base_dir:
        if not os.path.exists(args.sft_data_base_dir):
            raise ValueError(f"SFT data base directory does not exist: {args.sft_data_base_dir}")
        
        sft_data_dirs = []
        for item in sorted(os.listdir(args.sft_data_base_dir)):
            item_path = os.path.join(args.sft_data_base_dir, item)
            if os.path.isdir(item_path):
                has_video_folders = False
                for subitem in os.listdir(item_path):
                    subitem_path = os.path.join(item_path, subitem)
                    if os.path.isdir(subitem_path):
                        has_plan_steps = any("plan_step_" in f and "_to_plan_step_" in f 
                                            for f in os.listdir(subitem_path)
                                            if os.path.isdir(os.path.join(subitem_path, f)))
                        if has_plan_steps:
                            has_video_folders = True
                            break
                
                if has_video_folders:
                    sft_data_dirs.append(item_path)
        
        if not sft_data_dirs:
            print(f"No valid SFT data directories found in {args.sft_data_base_dir}")
            exit(0)
        
        print(f"Found {len(sft_data_dirs)} SFT data directories in base directory")
        if args.not_visualize:
            print(f"Excluding blocks: {args.not_visualize}")
        
        for sft_dir in sft_data_dirs:
            print(f"\\nGenerating visualization for: {sft_dir}")
            try:
                generate_html_visualization(sft_dir, args.not_visualize)
            except Exception as e:
                print(f"  ⚠️ Error generating visualization: {e}")
                continue
        
        print(f"\\n✅ Completed visualization for all {len(sft_data_dirs)} SFT data directories")

