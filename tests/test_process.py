from experiment_workbench.core.process import hidden_process_options


def test_hidden_process_options_are_empty_on_non_windows():
    assert hidden_process_options("posix") == {}

def test_windows_process_options_hide_console_when_running_on_windows():
    import os
    import subprocess

    if os.name != "nt":
        return

    options = hidden_process_options()
    assert options["creationflags"] & subprocess.CREATE_NO_WINDOW
    startup_info = options["startupinfo"]
    assert startup_info.dwFlags & subprocess.STARTF_USESHOWWINDOW
    assert startup_info.wShowWindow == subprocess.SW_HIDE
