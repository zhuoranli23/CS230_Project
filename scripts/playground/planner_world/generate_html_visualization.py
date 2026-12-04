#!/usr/bin/env python3
"""
Generate HTML visualization for VLM planning steps.
Creates standalone HTML files with embedded images and data.
"""

import json
import base64
import argparse
from pathlib import Path
import re


def encode_image_base64(image_path):
    """Convert image to base64 string for embedding in HTML."""
    try:
        with open(image_path, 'rb') as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error encoding image {image_path}: {e}")
        return None


def read_text_file(file_path):
    """Read text file content safely."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None


def read_json_file(file_path):
    """Read and parse JSON file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error reading JSON {file_path}: {e}")
        return None


def parse_plan_file(plan_content):
    """Extract LLM input and output from plan.txt file."""
    if not plan_content:
        return None, None
    
    llm_input = None
    llm_output = None
    
    # Find LLM input section
    input_match = re.search(r'llm input\n(.*?)(?=llm output|$)', plan_content, re.DOTALL)
    if input_match:
        llm_input = input_match.group(1).strip()
    
    # Find LLM output section
    output_match = re.search(r'llm output\n(.*?)(?=--+|plan\n|$)', plan_content, re.DOTALL)
    if output_match:
        llm_output = output_match.group(1).strip()
    
    return llm_input, llm_output


def generate_step_html_old(step_dir, step_num):
    """Generate HTML for a single planning step."""
    step_path = Path(step_dir)
    
    # Read all files
    img_path = step_path / "img_for_state_classification.png"
    if not img_path.exists():
        img_path = step_path / "img_0.png"  # Fallback
    
    img_base64 = encode_image_base64(img_path) if img_path.exists() else None
    
    classify_state = read_text_file(step_path / "classify_state.txt")
    plan_content = read_text_file(step_path / "plan.txt")
    predicted_plan = read_text_file(step_path / "predicted_plan.txt")
    gt_plan = read_text_file(step_path / "gt_plan.txt")
    eval_with_gt = read_text_file(step_path / "evaluation_with_gt_plan.txt")
    eval_without_gt = read_json_file(step_path / "evaluation_without_gt_plan.json")
    
    # Parse plan file for LLM input/output
    llm_input, llm_output = parse_plan_file(plan_content)
    
    # Build HTML for this step
    html = f'''
    <div class="planning-step" id="step-{step_num}">
        <h2 class="step-header" onclick="toggleStep('step-{step_num}')">
            <span class="toggle-icon">▶</span> Planning Step {step_num}
        </h2>
        <div class="step-content" id="step-{step_num}-content">
            <div class="step-single-column">
                <!-- Input Section -->
                <div class="main-section">
                    <h3>Input</h3>
                    <div class="section">
                        <h4>Input Image</h4>
                        {f'<img src="data:image/png;base64,{img_base64}" alt="Input image" class="input-image">' if img_base64 else '<p class="no-data">No image available</p>'}
                    </div>
                    <div class="section">
                        <h4>State Classification</h4>
                        <pre class="code-block">{classify_state or "No state classification available"}</pre>
                    </div>
                </div>
                
                <!-- Processing Section -->
                <div class="main-section">
                    <h3>Processing</h3>
                    <div class="section">
                        <h4>LLM Input</h4>
                        <pre class="code-block scrollable">{llm_input or "No LLM input found"}</pre>
                    </div>
                    <div class="section">
                        <h4>LLM Output</h4>
                        <pre class="code-block scrollable">{llm_output or "No LLM output found"}</pre>
                    </div>
                    <div class="section">
                        <h4>Parsed Plan</h4>
                        <pre class="code-block">{predicted_plan or "No predicted plan available"}</pre>
                    </div>
                </div>
                
                <!-- Evaluation Section -->
                <div class="main-section">
                    <h3>Evaluation</h3>
                    <div class="section">
                        <h4>Ground Truth Plan</h4>
                        <pre class="code-block">{gt_plan or "No ground truth plan available"}</pre>
                    </div>
                    <div class="section">
                        <h4>Evaluation with GT Plan</h4>
                        <pre class="code-block">{eval_with_gt or "No evaluation available"}</pre>
                    </div>
                    <div class="section">
                        <h4>Evaluation without GT Plan</h4>
                        <pre class="code-block">{json.dumps(eval_without_gt, indent=2) if eval_without_gt else "No evaluation available"}</pre>
                    </div>
                </div>
            </div>
        </div>
    </div>
    '''
    
    return html


def generate_step_html_new(step_dir, step_num):
    """Generate HTML for a single planning step."""
    step_path = Path(step_dir)
    
    # Read all files
    img_path = step_path / "img_current_observation.png"
    if not img_path.exists():
        img_path = step_path / "img_0.png"  # Fallback
    
    img_base64 = encode_image_base64(img_path) if img_path.exists() else None
    
    object_detection = read_text_file(step_path / "object_detection.txt")
    predicate_evaluation = read_text_file(step_path / "predicate_evaluation.txt")
    belief_state = read_text_file(step_path / "belief_update.txt")

    # classify_state = read_text_file(step_path / "classify_state.txt")
    # plan_content = read_text_file(step_path / "plan.txt")
    plan_content = read_text_file(step_path / "plan_generation.txt")
    predicted_plan = read_text_file(step_path / "predicted_plan.txt")
    gt_plan = read_text_file(step_path / "gt_plan.txt")
    eval_with_gt = read_text_file(step_path / "evaluation_with_gt_plan.txt")
    eval_without_gt = read_json_file(step_path / "evaluation_without_gt_plan.json")
    
    # Parse plan file for LLM input/output
    llm_input, llm_output = parse_plan_file(plan_content)
    
    # Build HTML for this step
    html = f'''
    <div class="planning-step" id="step-{step_num}">
        <h2 class="step-header" onclick="toggleStep('step-{step_num}')">
            <span class="toggle-icon">▶</span> Planning Step {step_num}
        </h2>
        <div class="step-content" id="step-{step_num}-content">
            <div class="step-single-column">
                <!-- Perception Section -->
                <div class="main-section">
                    <h3>Perception</h3>
                    <div class="section">
                        <h4>Input Image</h4>
                        {f'<img src="data:image/png;base64,{img_base64}" alt="Input image" class="input-image">' if img_base64 else '<p class="no-data">No image available</p>'}
                    </div>
                    <div class="section">
                        <h4>Object Detection</h4>
                        <pre class="code-block">{object_detection or "No object detection available"}</pre>
                    </div>
                    <div class="section">
                        <h4>Predicate Evaluation</h4>
                        <pre class="code-block">{predicate_evaluation or "No predicate evaluation available"}</pre>
                    </div>
                    <div class="section">
                        <h4>Belief State Update</h4>
                        <pre class="code-block">{belief_state or "No belief state update available"}</pre>
                    </div>
                </div>
                
                <!-- Planning Section -->
                <div class="main-section">
                    <h3>Planning</h3>
                    <div class="section">
                        <h4>LLM Input</h4>
                        <pre class="code-block scrollable">{llm_input or "No LLM input found"}</pre>
                    </div>
                    <div class="section">
                        <h4>LLM Output</h4>
                        <pre class="code-block scrollable">{llm_output or "No LLM output found"}</pre>
                    </div>
                    <div class="section">
                        <h4>Parsed Plan</h4>
                        <pre class="code-block">{predicted_plan or "No predicted plan available"}</pre>
                    </div>
                </div>
                
                <!-- Evaluation Section -->
                <div class="main-section">
                    <h3>Evaluation</h3>
                    <div class="section">
                        <h4>Ground Truth Plan</h4>
                        <pre class="code-block">{gt_plan or "No ground truth plan available"}</pre>
                    </div>
                    <div class="section">
                        <h4>Evaluation with GT Plan</h4>
                        <pre class="code-block">{eval_with_gt or "No evaluation available"}</pre>
                    </div>
                    <div class="section">
                        <h4>Evaluation without GT Plan</h4>
                        <pre class="code-block">{json.dumps(eval_without_gt, indent=2) if eval_without_gt else "No evaluation available"}</pre>
                    </div>
                </div>
            </div>
        </div>
    </div>
    '''
    
    return html


def generate_folder_html(folder_path, use_old_visualization=False):
    """Generate complete HTML for an IMG folder."""
    folder_path = Path(folder_path)
    folder_name = folder_path.name
    
    # Find all plan_step directories
    step_dirs = sorted([d for d in folder_path.iterdir() if d.is_dir() and d.name.startswith("plan_step_")])
    
    # Generate HTML for each step
    steps_html = []
    for step_dir in step_dirs:
        step_num = int(step_dir.name.split("_")[-1])
        step_html = generate_step_html_old(step_dir, step_num) if use_old_visualization else generate_step_html_new(step_dir, step_num)
        steps_html.append(step_html)
    
    # Create complete HTML document
    html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VLM Planning Visualization - {folder_name}</title>
    <style>
        {get_css_styles()}
    </style>
    <script>
        {get_javascript()}
    </script>
</head>
<body>
    <div class="container">
        <h1>VLM Planning Visualization: {folder_name}</h1>
        <p class="subtitle">Total Steps: {len(steps_html)}</p>
        
        <div class="controls">
            <button onclick="expandAll()">Expand All</button>
            <button onclick="collapseAll()">Collapse All</button>
        </div>
        
        {"".join(steps_html)}
    </div>
</body>
</html>'''
    
    return html_content


def get_css_styles():
    """Return CSS styles for the HTML visualization."""
    return '''
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            color: #333;
            background-color: #f5f5f5;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }
        
        h1 {
            text-align: center;
            color: #2c3e50;
            margin-bottom: 10px;
        }
        
        .subtitle {
            text-align: center;
            color: #7f8c8d;
            margin-bottom: 30px;
        }
        
        .controls {
            text-align: center;
            margin-bottom: 20px;
        }
        
        .controls button {
            background-color: #3498db;
            color: white;
            border: none;
            padding: 10px 20px;
            margin: 0 5px;
            border-radius: 5px;
            cursor: pointer;
            font-size: 14px;
        }
        
        .controls button:hover {
            background-color: #2980b9;
        }
        
        .planning-step {
            background: white;
            border-radius: 8px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .step-header {
            background-color: #34495e;
            color: white;
            padding: 15px 20px;
            cursor: pointer;
            display: flex;
            align-items: center;
            font-size: 18px;
        }
        
        .step-header:hover {
            background-color: #2c3e50;
        }
        
        .toggle-icon {
            margin-right: 10px;
            transition: transform 0.3s;
        }
        
        .step-header.expanded .toggle-icon {
            transform: rotate(90deg);
        }
        
        .step-content {
            display: none;
            padding: 20px;
        }
        
        .step-content.show {
            display: block;
        }
        
        .step-single-column {
            max-width: 1000px;
            margin: 0 auto;
        }
        
        .main-section {
            background-color: #f8f9fa;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
        }
        
        .main-section h3 {
            color: #2c3e50;
            margin-bottom: 15px;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }
        
        .section {
            margin-bottom: 20px;
        }
        
        .section h4 {
            color: #34495e;
            margin-bottom: 10px;
            font-size: 14px;
        }
        
        .code-block {
            background-color: #2c3e50;
            color: #ecf0f1;
            padding: 10px;
            border-radius: 5px;
            font-family: 'Courier New', monospace;
            font-size: 12px;
            overflow-x: auto;
            white-space: pre-wrap;
            word-wrap: break-word;
            max-height: 300px;
            overflow-y: auto;
        }
        
        .scrollable {
            max-height: 400px;
            overflow-y: auto;
        }
        
        .input-image {
            max-width: 100%;
            max-height: 400px;
            height: auto;
            object-fit: contain;
            display: block;
            margin: 0 auto;
            border-radius: 5px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .no-data {
            color: #7f8c8d;
            font-style: italic;
            text-align: center;
            padding: 20px;
        }
        
    '''


def get_javascript():
    """Return JavaScript for interactive features."""
    return '''
        function toggleStep(stepId) {
            const content = document.getElementById(stepId + '-content');
            const header = content.previousElementSibling;
            
            content.classList.toggle('show');
            header.classList.toggle('expanded');
        }
        
        function expandAll() {
            const contents = document.querySelectorAll('.step-content');
            const headers = document.querySelectorAll('.step-header');
            
            contents.forEach(content => content.classList.add('show'));
            headers.forEach(header => header.classList.add('expanded'));
        }
        
        function collapseAll() {
            const contents = document.querySelectorAll('.step-content');
            const headers = document.querySelectorAll('.step-header');
            
            contents.forEach(content => content.classList.remove('show'));
            headers.forEach(header => header.classList.remove('expanded'));
        }
    '''


def main():
    """Main function to generate HTML visualizations."""
    parser = argparse.ArgumentParser(description='Generate HTML visualization for VLM planning steps')
    parser.add_argument('--folder', required=True, help='Path to directory containing IMG folders or specific IMG folder')
    parser.add_argument('--output-name', default='visualization.html', help='Name of output HTML file')
    parser.add_argument('--old', action='store_true', help='Use old visualization')
    
    args = parser.parse_args()
    path = Path(args.folder)
    
    if not path.exists():
        print(f"Error: Path {path} does not exist")
        return
    
    # Check if this is an IMG folder or parent directory
    if path.name.startswith('IMG_'):
        # Process single IMG folder
        folders_to_process = [path]
    else:
        # Find all IMG folders
        folders_to_process = sorted([d for d in path.iterdir() if d.is_dir() and d.name.startswith('IMG_')])
    
    if not folders_to_process:
        print("No IMG folders found to process")
        return
    
    # Process each folder
    for folder in folders_to_process:
        print(f"Processing {folder.name}...")
        
        try:
            html_content = generate_folder_html(folder, args.old)
            output_path = folder / args.output_name
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            print(f"  ✓ Generated {output_path}")
        except Exception as e:
            print(f"  ✗ Error processing {folder.name}: {e}")
    
    print(f"\nCompleted! Generated {len(folders_to_process)} visualization(s)")


if __name__ == "__main__":
    main()