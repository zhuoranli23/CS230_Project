#!/usr/bin/env python3
"""
Visualization script for VLM task planner results.

This script generates an interactive HTML visualization from experiment results,
allowing easy exploration of planner inputs, outputs, and evaluations.

Usage:
    python visualize_planner_results.py --experiment_dir /path/to/experiment_folder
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


def load_dataset_results(dataset_dir: str) -> Dict[str, Any]:
    """Load all results from a dataset directory (test or subsampled_train)."""
    results = {
        "evaluation_summary": None,
        "examples": []
    }
    
    # Load evaluation summary
    eval_summary_path = os.path.join(dataset_dir, "evaluation_summary.json")
    if os.path.exists(eval_summary_path):
        results["evaluation_summary"] = load_json_file(eval_summary_path)
    
    # Load all example folders
    if not os.path.exists(dataset_dir):
        return results
    
    example_folders = sorted([d for d in os.listdir(dataset_dir) 
                             if os.path.isdir(os.path.join(dataset_dir, d))])
    
    for example_folder in example_folders:
        example_dir = os.path.join(dataset_dir, example_folder)
        
        example_data = {
            "name": example_folder,
            "img_current_observation": None,
            "belief_state": None,
            "goal": None,
            "action_history": None,
            "action_catalog": None,
            "prompt": None,
            "output": None,
            "pred_plan": None,
            "pred_action_sequence": None,
            "gt_plan": None,
            "gt_action_sequence": None,
            "evaluation": None
        }
        
        # Load image
        img_path = os.path.join(example_dir, "img_current_observation.png")
        if os.path.exists(img_path):
            example_data["img_current_observation"] = encode_image_to_base64(img_path)
        
        # Load JSON files
        for json_file in ["belief_state.json", "goal.json", "action_history.json", 
                         "pred_plan.json", "pred_action_sequence.json", 
                         "gt_plan.json", "gt_action_sequence.json", "evaluation.json"]:
            file_path = os.path.join(example_dir, json_file)
            if os.path.exists(file_path):
                key = json_file.replace(".json", "")
                example_data[key] = load_json_file(file_path)
        
        # Load text files
        for text_file, key in [("action_catalog.txt", "action_catalog"),
                               ("prompt.txt", "prompt"),
                               ("output.txt", "output")]:
            file_path = os.path.join(example_dir, text_file)
            if os.path.exists(file_path):
                example_data[key] = load_text_file(file_path)
        
        results["examples"].append(example_data)
    
    return results


def generate_html_visualization(experiment_dir: str, not_visualize: List[str] = None):
    """Generate HTML visualization for planner results."""
    
    if not_visualize is None:
        not_visualize = []
    
    experiment_name = os.path.basename(experiment_dir.rstrip('/'))
    
    # Load config
    config_path = os.path.join(experiment_dir, "config.yaml")
    config_content = load_text_file(config_path) if os.path.exists(config_path) else "Config file not found"
    
    # Load test and train results
    test_results = load_dataset_results(os.path.join(experiment_dir, "test"))
    train_results = load_dataset_results(os.path.join(experiment_dir, "subsampled_train"))
    
    # Generate dataset sections
    test_section_html = generate_dataset_section("Test Dataset Results", "test", test_results, not_visualize)
    train_section_html = generate_dataset_section("Subsampled Train Dataset Results", "subsampled_train", train_results, not_visualize)
    
    # Generate HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Planner Visualization: {experiment_name}</title>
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
        
        .config-section {{
            background-color: #f8f9fa;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 30px;
            border-left: 4px solid #3498db;
        }}
        
        .config-section h2 {{
            color: #2c3e50;
            margin-bottom: 15px;
            font-size: 1.5em;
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
        
        .evaluation-summary {{
            background-color: #e8f5e9;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
            border-left: 4px solid #4caf50;
        }}
        
        .evaluation-summary h3 {{
            color: #2e7d32;
            margin-bottom: 15px;
        }}
        
        .metric {{
            display: inline-block;
            margin: 10px 20px 10px 0;
            padding: 10px 15px;
            background-color: white;
            border-radius: 5px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        
        .metric-name {{
            font-weight: 600;
            color: #555;
        }}
        
        .metric-value {{
            font-size: 1.2em;
            color: #2e7d32;
            font-weight: 700;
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
        
        .planner-section {{
            margin: 30px 0;
            padding: 20px;
            background-color: #fff;
            border-radius: 5px;
            border: 2px solid #e0e0e0;
        }}
        
        .planner-section-title {{
            font-size: 1.2em;
            font-weight: 700;
            color: #495057;
            margin-bottom: 15px;
            padding: 10px;
            background-color: #e9ecef;
            border-radius: 5px;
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
        <h1>Planner Visualization: {experiment_name}</h1>
        
        <div class="button-container">
            <button class="control-button" onclick="toggleAll()">Expand All / Collapse All</button>
        </div>
        
        <div class="config-section">
            <h2>Planner Configuration</h2>
            <pre>{config_content}</pre>
        </div>
        
        {test_section_html}
        
        {train_section_html}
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
    
    # Write HTML file - always save to experiment_dir/visualization.html
    output_path = os.path.join(experiment_dir, "visualization.html")
    
    with open(output_path, 'w') as f:
        f.write(html_content)
    
    print(f"✅ Generated visualization: {output_path}")
    print(f"   Open in browser to view results")
    
    return output_path


def generate_dataset_section(title: str, dataset_type: str, dataset_results: Dict[str, Any], not_visualize: List[str] = None) -> str:
    """Generate HTML for a dataset section (test or subsampled_train)."""
    
    if not_visualize is None:
        not_visualize = []
    
    section_id = f"section_{dataset_type}"
    
    # Generate evaluation summary HTML
    eval_summary_html = ""
    if dataset_results["evaluation_summary"]:
        summary = dataset_results["evaluation_summary"]
        metrics_html = ""
        
        for metric in ["Presence", "Extra Steps", "Ordering"]:
            if metric in summary:
                mean = summary[metric].get("mean", 0)
                std = summary[metric].get("std", 0)
                metrics_html += f"""
                <div class="metric">
                    <span class="metric-name">{metric}:</span>
                    <span class="metric-value">{mean:.3f} ± {std:.3f}</span>
                </div>
                """
        
        num_examples = summary.get("num_examples", 0)
        
        eval_summary_html = f"""
        <div class="evaluation-summary">
            <h3>Evaluation Summary</h3>
            <div>
                {metrics_html}
                <div class="metric">
                    <span class="metric-name">Number of Examples:</span>
                    <span class="metric-value">{num_examples}</span>
                </div>
            </div>
        </div>
        """
    
    # Generate examples HTML
    examples_html = ""
    for example in dataset_results["examples"]:
        examples_html += generate_example_html(example, dataset_type, not_visualize)
    
    return f"""
    <div class="section-bar" id="{section_id}_bar" onclick="toggleSection('{section_id}')">
        <span>{title}</span>
    </div>
    <div class="section-content" id="{section_id}">
        {eval_summary_html}
        {examples_html}
    </div>
    """


def generate_example_html(example: Dict[str, Any], dataset_type: str, not_visualize: List[str] = None) -> str:
    """Generate HTML for a single data example."""
    
    if not_visualize is None:
        not_visualize = []
    
    # Normalize not_visualize items to lowercase for case-insensitive matching
    not_visualize_normalized = [item.lower().strip() for item in not_visualize]
    
    def should_visualize(block_name: str) -> bool:
        """Check if a block should be visualized based on not_visualize list."""
        return block_name.lower() not in not_visualize_normalized
    
    example_name = example["name"]
    subsection_id = f"example_{dataset_type}_{example_name}".replace("/", "_").replace(" ", "_")
    
    # Planner Input Section
    planner_input_html = '<div class="planner-section"><div class="planner-section-title">Planner Input</div>'
    
    # Image
    if example["img_current_observation"] and should_visualize("image observation"):
        planner_input_html += f"""
        <div class="block">
            <div class="block-title">Image Observation</div>
            <div class="image-container">
                <img src="data:image/png;base64,{example['img_current_observation']}" alt="Current Observation">
            </div>
        </div>
        """
    
    # Belief State
    if example["belief_state"] and should_visualize("belief state"):
        planner_input_html += f"""
        <div class="block">
            <div class="block-title">Belief State</div>
            <div class="block-content">
                {format_json_html(example['belief_state'])}
            </div>
        </div>
        """
    
    # Goal
    if example["goal"] and should_visualize("goal"):
        planner_input_html += f"""
        <div class="block">
            <div class="block-title">Goal</div>
            <div class="block-content">
                {format_json_html(example['goal'])}
            </div>
        </div>
        """
    
    # Action History
    if example["action_history"] and should_visualize("action history"):
        planner_input_html += f"""
        <div class="block">
            <div class="block-title">Action History</div>
            <div class="block-content">
                {format_json_html(example['action_history'])}
            </div>
        </div>
        """
    
    # Action Catalog (renamed to Action Space)
    if example["action_catalog"] and should_visualize("action space"):
        planner_input_html += f"""
        <div class="block">
            <div class="block-title">Action Space</div>
            <div class="block-content">
                <pre>{example['action_catalog']}</pre>
            </div>
        </div>
        """
    
    # Prompt
    if example["prompt"] and should_visualize("prompt"):
        planner_input_html += f"""
        <div class="block">
            <div class="block-title">Prompt</div>
            <div class="block-content">
                <pre>{example['prompt']}</pre>
            </div>
        </div>
        """
    
    planner_input_html += '</div>'
    
    # Planner Output Section
    planner_output_html = '<div class="planner-section"><div class="planner-section-title">Planner Output</div>'
    
    # Output
    if example["output"] and should_visualize("output"):
        planner_output_html += f"""
        <div class="block">
            <div class="block-title">Output</div>
            <div class="block-content">
                <pre>{example['output']}</pre>
            </div>
        </div>
        """
    
    # Predicted Plan
    if example["pred_plan"] and should_visualize("predicted plan"):
        planner_output_html += f"""
        <div class="block">
            <div class="block-title">Predicted Plan</div>
            <div class="block-content">
                {format_json_html(example['pred_plan'])}
            </div>
        </div>
        """
    
    # Predicted Action Sequence
    if example["pred_action_sequence"] and should_visualize("predicted action sequence"):
        planner_output_html += f"""
        <div class="block">
            <div class="block-title">Predicted Action Sequence</div>
            <div class="block-content">
                {format_json_html(example['pred_action_sequence'])}
            </div>
        </div>
        """
    
    planner_output_html += '</div>'
    
    # Evaluation Section
    evaluation_html = '<div class="planner-section"><div class="planner-section-title">Evaluation</div>'
    
    # Ground Truth Plan
    if example["gt_plan"] and should_visualize("ground truth plan"):
        evaluation_html += f"""
        <div class="block">
            <div class="block-title">Ground Truth Plan</div>
            <div class="block-content">
                {format_json_html(example['gt_plan'])}
            </div>
        </div>
        """
    
    # Ground Truth Action Sequence
    if example["gt_action_sequence"] and should_visualize("ground truth action sequence"):
        evaluation_html += f"""
        <div class="block">
            <div class="block-title">Ground Truth Action Sequence</div>
            <div class="block-content">
                {format_json_html(example['gt_action_sequence'])}
            </div>
        </div>
        """
    
    # Predicted Action Sequence (duplicated for comparison)
    if example["pred_action_sequence"] and should_visualize("predicted action sequence"):
        evaluation_html += f"""
        <div class="block">
            <div class="block-title">Predicted Action Sequence</div>
            <div class="block-content">
                {format_json_html(example['pred_action_sequence'])}
            </div>
        </div>
        """
    
    # Evaluation Metrics
    if example["evaluation"] and should_visualize("evaluation"):
        evaluation_html += f"""
        <div class="block">
            <div class="block-title">Evaluation</div>
            <div class="block-content">
                {format_json_html(example['evaluation'])}
            </div>
        </div>
        """
    
    evaluation_html += '</div>'
    
    return f"""
    <div class="data-example">
        <div class="subsection-bar" id="{subsection_id}_bar" onclick="toggleSection('{subsection_id}')">
            <span>{example_name}</span>
        </div>
        <div class="subsection-content" id="{subsection_id}">
            {planner_input_html}
            {planner_output_html}
            {evaluation_html}
        </div>
    </div>
    """


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize VLM task planner results")
    parser.add_argument(
        "--experiment_dir",
        type=str,
        default=None,
        help="Path to a single experiment directory containing results"
    )
    parser.add_argument(
        "--experiment_base_dir",
        type=str,
        default=None,
        help="Path to a base directory containing multiple experiment directories (will visualize all)"
    )
    parser.add_argument(
        "--not_visualize",
        type=str,
        nargs='+',
        default=[],
        help="List of blocks to exclude from visualization (e.g., 'belief state' 'action history')"
    )
    
    args = parser.parse_args()
    
    if args.experiment_dir and args.experiment_base_dir:
        raise ValueError("Cannot specify both --experiment_dir and --experiment_base_dir. Please use only one.")
    
    if not args.experiment_dir and not args.experiment_base_dir:
        raise ValueError("Must specify either --experiment_dir or --experiment_base_dir")
    
    if args.experiment_dir:
        if not os.path.exists(args.experiment_dir):
            raise ValueError(f"Experiment directory does not exist: {args.experiment_dir}")
        
        print(f"Generating visualization for single experiment: {args.experiment_dir}")
        if args.not_visualize:
            print(f"Excluding blocks: {args.not_visualize}")
        
        generate_html_visualization(args.experiment_dir, args.not_visualize)
    
    elif args.experiment_base_dir:
        if not os.path.exists(args.experiment_base_dir):
            raise ValueError(f"Experiment base directory does not exist: {args.experiment_base_dir}")
        
        experiment_dirs = []
        for item in sorted(os.listdir(args.experiment_base_dir)):
            item_path = os.path.join(args.experiment_base_dir, item)
            if os.path.isdir(item_path):
                has_config = os.path.exists(os.path.join(item_path, "config.yaml"))
                has_test = os.path.exists(os.path.join(item_path, "test"))
                has_train = os.path.exists(os.path.join(item_path, "subsampled_train"))
                
                if has_config and (has_test or has_train):
                    experiment_dirs.append(item_path)
        
        if not experiment_dirs:
            print(f"No valid experiment directories found in {args.experiment_base_dir}")
            exit(0)
        
        print(f"Found {len(experiment_dirs)} experiment directories in base directory")
        if args.not_visualize:
            print(f"Excluding blocks: {args.not_visualize}")
        
        for exp_dir in experiment_dirs:
            print(f"\\nGenerating visualization for: {exp_dir}")
            try:
                generate_html_visualization(exp_dir, args.not_visualize)
            except Exception as e:
                print(f"  ⚠️ Error generating visualization: {e}")
                continue
        
        print(f"\\n✅ Completed visualization for all {len(experiment_dirs)} experiments")


