import os
import json
import argparse
from pathlib import Path
from typing import Dict, List
import numpy as np
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


def find_experiment_folder(model_path: str) -> Path:
    """Find the most recent experiment folder in a model directory."""
    model_path = Path(model_path)
    
    # If this is already an experiment folder (contains IMG_* folders), return it
    if any(d.name.startswith("IMG_") for d in model_path.iterdir() if d.is_dir()):
        return model_path
    
    # Otherwise, look for timestamp folders (YYYYMMDD_HHMMSS format)
    timestamp_folders = []
    for folder in model_path.iterdir():
        if folder.is_dir() and len(folder.name) == 15 and folder.name[8] == '_':
            try:
                # Verify it's a valid timestamp format
                date_part = folder.name[:8]
                time_part = folder.name[9:]
                if date_part.isdigit() and time_part.isdigit():
                    timestamp_folders.append(folder)
            except:
                pass
    
    if not timestamp_folders:
        raise ValueError(f"No experiment folders found in {model_path}")
    
    # Return the most recent one
    return sorted(timestamp_folders, key=lambda x: x.name)[-1]


def load_aggregated_results(folder_path: str) -> Dict:
    """Load aggregated results from a folder."""
    folder_path = Path(folder_path)
    
    # Find the actual experiment folder
    experiment_folder = find_experiment_folder(folder_path)
    json_path = experiment_folder / "aggregated_results.json"
    
    if not json_path.exists():
        # Try to generate it
        print(f"No aggregated results found in {experiment_folder}, generating...")
        import subprocess
        script_path = Path(__file__).parent / "aggregate_evaluation_results.py"
        result = subprocess.run([
            "python", str(script_path), str(experiment_folder)
        ], capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Failed to generate results for {experiment_folder}: {result.stderr}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
        # Store the actual experiment path used
        data['_experiment_path'] = str(experiment_folder)
        return data


def extract_model_name(folder_path: str) -> str:
    """Extract model name from folder path."""
    path_parts = Path(folder_path).parts
    # Look for test_* folders which contain model names
    for part in path_parts:
        if part.startswith("test_") and part != "test_planner_world_v0":
            # Remove "test_" prefix for cleaner name
            return part.replace("test_", "")
    # Fallback to folder name
    return Path(folder_path).name


def format_metric_value(stats: Dict) -> str:
    """Format a metric value with mean ± std."""
    if not stats:
        return "N/A"
    return f"{stats['mean']:.2f} ± {stats['std']:.2f}"


def compare_models(folders: List[str], output_path: str = None):
    """Compare results across multiple model folders."""
    results = {}
    model_names = []
    
    # Load results for each model
    for folder in folders:
        try:
            model_name = extract_model_name(folder)
            if model_name in results:
                # Make name unique
                count = 1
                while f"{model_name}_{count}" in results:
                    count += 1
                model_name = f"{model_name}_{count}"
            
            loaded_results = load_aggregated_results(folder)
            results[model_name] = loaded_results
            model_names.append(model_name)
            actual_path = loaded_results.get('_experiment_path', folder)
            print(f"Loaded results for: {model_name} (from {actual_path})")
        except Exception as e:
            print(f"Error loading {folder}: {e}")
            continue
    
    if not results:
        print("No valid results found!")
        return
    
    # Prepare comparison data
    metrics = ["Coverage", "Ordering", "Completeness", "Image Grounded", "Overall"]
    eval_types = ["with_gt", "without_gt"]
    
    # Create comparison tables
    for eval_type in eval_types:
        print(f"\n{'='*80}")
        print(f"COMPARISON - {eval_type.upper().replace('_', ' ')} PLAN")
        print('='*80)
        
        table_data = []
        for metric in metrics:
            row = [metric]
            for model_name in model_names:
                model_results = results[model_name]
                key = f"overall_aggregated_{eval_type}"
                if key in model_results and metric in model_results[key]:
                    value = format_metric_value(model_results[key][metric])
                else:
                    value = "N/A"
                row.append(value)
            table_data.append(row)
        
        # Add sample size row
        sample_row = ["Sample Size"]
        for model_name in model_names:
            model_results = results[model_name]
            key = f"overall_{eval_type}"
            if key in model_results:
                sample_row.append(len(model_results[key]))
            else:
                sample_row.append("N/A")
        table_data.append(sample_row)
        
        headers = ["Metric"] + model_names
        
        # Print table manually
        # Calculate column widths
        col_widths = [max(len(str(row[i])) for row in [headers] + table_data) for i in range(len(headers))]
        
        # Print header
        header_line = " | ".join(f"{headers[i]:<{col_widths[i]}}" for i in range(len(headers)))
        print(header_line)
        print("-" * len(header_line))
        
        # Print data rows
        for row in table_data:
            row_line = " | ".join(f"{str(row[i]):<{col_widths[i]}}" for i in range(len(row)))
            print(row_line)
    
    # Create detailed comparison DataFrame
    if output_path:
        if HAS_PANDAS:
            comparison_data = []
            for eval_type in eval_types:
                for metric in metrics:
                    for model_name in model_names:
                        model_results = results[model_name]
                        key = f"overall_aggregated_{eval_type}"
                        if key in model_results and metric in model_results[key]:
                            stats = model_results[key][metric]
                            comparison_data.append({
                                'Model': model_name,
                                'Evaluation Type': eval_type,
                                'Metric': metric,
                                'Mean': stats['mean'],
                                'Std': stats['std'],
                                'Min': stats['min'],
                                'Max': stats['max'],
                                'Count': stats['count']
                            })
            
            df = pd.DataFrame(comparison_data)
            
            # Save to CSV
            csv_path = output_path if output_path.endswith('.csv') else output_path.replace('.json', '.csv')
            df.to_csv(csv_path, index=False)
            print(f"\nDetailed comparison saved to: {csv_path}")
            
            # Create pivot tables for easier comparison
            for eval_type in eval_types:
                pivot_df = df[df['Evaluation Type'] == eval_type].pivot(
                    index='Model', columns='Metric', values='Mean'
                )
                pivot_path = csv_path.replace('.csv', f'_{eval_type}_pivot.csv')
                pivot_df.to_csv(pivot_path)
                print(f"Pivot table for {eval_type} saved to: {pivot_path}")
        else:
            # Save without pandas
            import csv
            csv_path = output_path if output_path.endswith('.csv') else output_path.replace('.json', '.csv')
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Model', 'Evaluation Type', 'Metric', 'Mean', 'Std', 'Min', 'Max', 'Count'])
                for eval_type in eval_types:
                    for metric in metrics:
                        for model_name in model_names:
                            model_results = results[model_name]
                            key = f"overall_aggregated_{eval_type}"
                            if key in model_results and metric in model_results[key]:
                                stats = model_results[key][metric]
                                writer.writerow([
                                    model_name, eval_type, metric,
                                    f"{stats['mean']:.2f}", f"{stats['std']:.2f}",
                                    stats['min'], stats['max'], stats['count']
                                ])
            print(f"\nDetailed comparison saved to: {csv_path}")
    
    # Print summary statistics
    print(f"\n{'='*80}")
    print("SUMMARY")
    print('='*80)
    print(f"Models compared: {len(model_names)}")
    for i, (name, folder) in enumerate(zip(model_names, folders)):
        print(f"{i+1}. {name}: {folder}")


def find_all_model_folders(base_path: str) -> List[str]:
    """Find all model folders in the base directory."""
    base_path = Path(base_path)
    model_folders = []
    
    for folder in base_path.iterdir():
        if folder.is_dir() and folder.name.startswith("test_") and folder.name != "test_planner_world_v0":
            # Check if it has experiment subfolders
            has_experiments = any(
                subfolder.is_dir() and len(subfolder.name) == 15 and subfolder.name[8] == '_'
                for subfolder in folder.iterdir()
            )
            if has_experiments:
                model_folders.append(str(folder))
    
    return sorted(model_folders)


def main():
    parser = argparse.ArgumentParser(
        description="Compare planner world evaluation results across multiple models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare two models
  python compare_models.py /path/to/model1/results /path/to/model2/results
  
  # Compare all models in a directory
  python compare_models.py --all /path/to/test_planner_world_v0
  
  # Compare with output file
  python compare_models.py /path/to/model1 /path/to/model2 --output comparison.csv
  
  # Compare all models with output
  python compare_models.py --all /path/to/test_planner_world_v0 --output all_models_comparison.csv
        """
    )
    parser.add_argument("folders", nargs='*', help="Paths to experiment folders to compare")
    parser.add_argument("--all", type=str, help="Compare all models in the given directory")
    parser.add_argument("--output", type=str, help="Output CSV file path for detailed comparison")
    
    args = parser.parse_args()
    
    # Determine which folders to compare
    if args.all:
        folders_to_compare = find_all_model_folders(args.all)
        if not folders_to_compare:
            print(f"No model folders found in {args.all}")
            return 1
        print(f"Found {len(folders_to_compare)} model folders to compare")
    else:
        if not args.folders or len(args.folders) < 2:
            print("Error: Please provide at least 2 folders to compare, or use --all")
            return 1
        folders_to_compare = args.folders
    
    try:
        compare_models(folders_to_compare, args.output)
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())