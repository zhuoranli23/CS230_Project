import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from collections import defaultdict
import csv


def read_evaluation_files(plan_step_dir: Path) -> Tuple[Dict, Dict]:
    """Read evaluation files from a plan step directory."""
    with_gt_path = plan_step_dir / "evaluation_with_gt_plan.txt"
    without_gt_path = plan_step_dir / "evaluation_without_gt_plan.json"
    
    with_gt_data = None
    without_gt_data = None
    
    if with_gt_path.exists():
        try:
            with open(with_gt_path, 'r') as f:
                with_gt_data = json.load(f)
        except Exception as e:
            print(f"Error reading {with_gt_path}: {e}")
    
    if without_gt_path.exists():
        try:
            with open(without_gt_path, 'r') as f:
                without_gt_data = json.load(f)
        except Exception as e:
            print(f"Error reading {without_gt_path}: {e}")
    
    return with_gt_data, without_gt_data


def aggregate_metrics(metrics_list: List[Dict]) -> Dict:
    """Aggregate metrics from a list of evaluations."""
    if not metrics_list:
        return {}
    
    metric_names = ["Presence", "Extra Steps", "Ordering"]
    # metric_names = ["Feasibility", "Ordering", "Completeness", "Common Sense Consistency", "Optimality", "Image Grounded", "Overall"]
    # metric_names = ["Coverage", "Ordering", "Completeness", "Image Grounded", "Overall"]
    # metric_names = ["Ordering", "Image Grounded"]
    aggregated = {}
    
    for metric in metric_names:
        values = [m[metric] for m in metrics_list if metric in m and isinstance(m[metric], (int, float))]
        if values:
            aggregated[metric] = {
                "mean": np.mean(values),
                "std": np.std(values),
                "min": np.min(values),
                "max": np.max(values),
                "count": len(values),
                "values": values
            }
    
    return aggregated


def process_experiment_folder(folder_path: str) -> Dict:
    """Process all evaluation files in an experiment folder."""
    folder_path = Path(folder_path)
    if not folder_path.exists():
        raise ValueError(f"Folder does not exist: {folder_path}")
    
    results = {
        "experiment_path": str(folder_path),
        "videos": {},
        "overall_with_gt": [],
        "overall_without_gt": []
    }
    
    # Find all video folders
    video_folders = sorted([f for f in folder_path.iterdir() if f.is_dir() and f.name.startswith("IMG_")])
    
    for video_folder in video_folders:
        video_name = video_folder.name
        results["videos"][video_name] = {
            "plan_steps": {},
            "with_gt_metrics": [],
            "without_gt_metrics": []
        }
        
        # Find all plan step folders
        plan_step_folders = sorted([f for f in video_folder.iterdir() if f.is_dir() and f.name.startswith("plan_step_")])
        
        for plan_step_folder in plan_step_folders:
            step_name = plan_step_folder.name
            with_gt_data, without_gt_data = read_evaluation_files(plan_step_folder)
            
            results["videos"][video_name]["plan_steps"][step_name] = {
                "with_gt": with_gt_data,
                "without_gt": without_gt_data
            }
            
            if with_gt_data:
                results["videos"][video_name]["with_gt_metrics"].append(with_gt_data)
                results["overall_with_gt"].append(with_gt_data)
            
            if without_gt_data:
                results["videos"][video_name]["without_gt_metrics"].append(without_gt_data)
                results["overall_without_gt"].append(without_gt_data)
    
    # Aggregate metrics for each video
    for video_name in results["videos"]:
        video_data = results["videos"][video_name]
        video_data["aggregated_with_gt"] = aggregate_metrics(video_data["with_gt_metrics"])
        video_data["aggregated_without_gt"] = aggregate_metrics(video_data["without_gt_metrics"])
    
    # Aggregate overall metrics
    results["overall_aggregated_with_gt"] = aggregate_metrics(results["overall_with_gt"])
    results["overall_aggregated_without_gt"] = aggregate_metrics(results["overall_without_gt"])
    
    return results


def print_statistics(results: Dict):
    """Print formatted statistics."""
    print("\n" + "="*80)
    print(f"EVALUATION RESULTS FOR: {results['experiment_path']}")
    print("="*80)
    
    # Overall statistics
    print("\n### OVERALL STATISTICS ###")
    print(f"\nTotal videos analyzed: {len(results['videos'])}")
    print(f"Total evaluations (with GT): {len(results['overall_with_gt'])}")
    print(f"Total evaluations (without GT): {len(results['overall_without_gt'])}")
    
    # Print overall metrics
    for eval_type, metrics in [("WITH GT PLAN", results["overall_aggregated_with_gt"]), 
                                ("WITHOUT GT PLAN", results["overall_aggregated_without_gt"])]:
        print(f"\n--- {eval_type} ---")
        if metrics:
            for metric_name, stats in metrics.items():
                print(f"\n{metric_name}:")
                print(f"  Mean: {stats['mean']:.2f} ± {stats['std']:.2f}")
                print(f"  Range: [{stats['min']:.0f}, {stats['max']:.0f}]")
                print(f"  Count: {stats['count']}")
    
    # Per-video statistics
    print("\n\n### PER-VIDEO STATISTICS ###")
    for video_name in sorted(results["videos"].keys()):
        video_data = results["videos"][video_name]
        print(f"\n{video_name}:")
        print(f"  Plan steps evaluated: {len(video_data['plan_steps'])}")
        
        for eval_type, metrics in [("with GT", video_data["aggregated_with_gt"]), 
                                    ("without GT", video_data["aggregated_without_gt"])]:
            if metrics:
                print(f"  {eval_type}:")
                for metric_name, stats in metrics.items():
                    print(f"    {metric_name}: {stats['mean']:.2f} ± {stats['std']:.2f} (n={stats['count']})")


def save_results(results: Dict, output_path: str):
    """Save results to JSON file."""
    # Custom JSON encoder to handle numpy types
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return super(NumpyEncoder, self).default(obj)
    
    # Remove the raw values to make the file smaller
    clean_results = json.loads(json.dumps(results, cls=NumpyEncoder))
    
    def remove_values(obj):
        if isinstance(obj, dict):
            if "values" in obj and isinstance(obj.get("values"), list):
                del obj["values"]
            for v in obj.values():
                remove_values(v)
        elif isinstance(obj, list):
            for item in obj:
                remove_values(item)
    
    remove_values(clean_results)
    
    with open(output_path, 'w') as f:
        json.dump(clean_results, f, indent=2, cls=NumpyEncoder)
    print(f"\nResults saved to: {output_path}")


def save_csv_summary(results: Dict, output_path: str):
    """Save summary statistics to CSV file."""
    csv_path = output_path.replace('.json', '.csv') if output_path.endswith('.json') else output_path + '.csv'
    
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        # Write header
        metrics = ["Presence", "Extra Steps", "Ordering"]
        # metrics = ["Feasibility", "Ordering", "Completeness", "Common Sense Consistency", "Optimality", "Image Grounded", "Overall"]
        # metrics = ["Coverage", "Ordering", "Completeness", "Image Grounded", "Overall"]
        # metrics = ["Ordering", "Image Grounded"]
        header = ["Video", "Evaluation Type", "Total Steps"]
        for metric in metrics:
            header.extend([f"{metric}_Mean", f"{metric}_Std", f"{metric}_Min", f"{metric}_Max"])
        writer.writerow(header)
        
        # Write overall statistics
        for eval_type in ["with_gt", "without_gt"]:
            row = ["OVERALL", eval_type]
            agg_key = f"overall_aggregated_{eval_type}"
            agg_data = results[agg_key]
            
            # Count total steps
            count_key = f"overall_{eval_type}"
            total_steps = len(results[count_key])
            row.append(total_steps)
            
            for metric in metrics:
                if metric in agg_data:
                    stats = agg_data[metric]
                    row.extend([f"{stats['mean']:.2f}", f"{stats['std']:.2f}", 
                               f"{stats['min']:.0f}", f"{stats['max']:.0f}"])
                else:
                    row.extend(["", "", "", ""])
            writer.writerow(row)
        
        # Write per-video statistics
        for video_name in sorted(results["videos"].keys()):
            video_data = results["videos"][video_name]
            for eval_type in ["with_gt", "without_gt"]:
                row = [video_name, eval_type]
                agg_key = f"aggregated_{eval_type}"
                agg_data = video_data[agg_key]
                
                # Count steps
                metrics_key = f"{eval_type}_metrics"
                total_steps = len(video_data[metrics_key])
                row.append(total_steps)
                
                for metric in metrics:
                    if metric in agg_data:
                        stats = agg_data[metric]
                        row.extend([f"{stats['mean']:.2f}", f"{stats['std']:.2f}", 
                                   f"{stats['min']:.0f}", f"{stats['max']:.0f}"])
                    else:
                        row.extend(["", "", "", ""])
                writer.writerow(row)
    
    print(f"CSV summary saved to: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Aggregate planner world evaluation results")
    parser.add_argument("--folder", type=str, required=True, help="Path to experiment folder")
    parser.add_argument("--output", type=str, help="Output JSON file path (defaults to folder/aggregated_results.json)")
    parser.add_argument("--verbose", action="store_true", help="Show detailed output")
    
    args = parser.parse_args()
    
    try:
        results = process_experiment_folder(args.folder)
        print_statistics(results)
        
        # Default output path to the experiment folder
        output_path = args.output
        if output_path is None:
            output_path = os.path.join(args.folder, "aggregated_results.json")
        
        save_results(results, output_path)
        save_csv_summary(results, output_path)
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())