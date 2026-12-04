import contextlib
import traceback

@contextlib.contextmanager
def exception_handler(debug_mode=False, error_msgs=[]):
    try:
        yield
    except Exception as e:
        print("!==!" * 20)
        # Extracts the least recent call stack entry, which is where the error occurred
        error_info = traceback.extract_tb(e.__traceback__)[-1]
        line_number = error_info.lineno
        file_name = error_info.filename
        print("We are in debug mode. After pdb, we are going back to the code.")
        print(f"An error occurred: {e}")
        print(f"Error at line {line_number} in file {file_name}")
        print("Here is the traceback:")
        traceback.print_exc()
        error_msgs.append(f"An error occurred: {e}")
        error_msgs.append(f"Error at line {line_number} in file {file_name}")
        error_msgs.append("Here is the traceback:")
        error_msgs.append(traceback.format_exc())
        if debug_mode:
            import pdb; pdb.set_trace()


if __name__ == "__main__":
    with exception_handler(debug_mode=True):
        print(0/0)
    print("This is printed in debug mode")

    with exception_handler(debug_mode=False):
        print(0/0)
    print("This is never printed")