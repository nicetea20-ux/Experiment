from experiment_workbench.core.process import hidden_process_options


def test_hidden_process_options_are_empty_on_non_windows():
    assert hidden_process_options("posix") == {}
