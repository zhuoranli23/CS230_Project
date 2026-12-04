import os
import json

objects_file = "outputs/detected_objects.json"
# output file
task_summary_file = "outputs/task_summary.txt"

def generate_task_summary():
    """Uses provided task description or asks user for input."""
    if os.path.exists(objects_file):
        with open(objects_file, "r") as f:
            detected_objects = json.load(f)
        print(f"[INFO] Detected Objects: {detected_objects}")
        task_description = input("Enter the natural language description of the task: ").strip()
        """Example saved in: task_summary.txt
        Pick up the kettle, open its lid, turn on the tap, fill the kettle, turn off the tap, replace the kettle lid, then put the kettle down on the counter.
        """
    else:
        print("[ERROR] No detected objects found. Run `detect_objects.py` first.")
        return

    with open(task_summary_file, "w") as f:
        f.write(task_description)
    print(f"[INFO] Saved task summary to {task_summary_file}")
    return task_description

if __name__ == "__main__":
    generate_task_summary()
