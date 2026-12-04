from contextlib import contextmanager
import sys

class FlushFile:
    """A file wrapper that automatically flushes after each write operation."""
    def __init__(self, file_obj):
        self.file_obj = file_obj
    
    def write(self, data):
        self.file_obj.write(data)
        self.file_obj.flush()
    
    def flush(self):
        self.file_obj.flush()


@contextmanager
def log_output_to_file(log_file_path):
    """Context manager to redirect stdout and stderr to a log file with immediate flushing."""
    # Save original stdout and stderr
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    try:
        with open(log_file_path, "w") as log_file:
            # Wrap the file to auto-flush on every write
            flushed_log = FlushFile(log_file)
            sys.stdout = flushed_log
            sys.stderr = flushed_log
            yield log_file_path
    finally:
        # Always restore original stdout/stderr
        sys.stdout = original_stdout
        sys.stderr = original_stderr