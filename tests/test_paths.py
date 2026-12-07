from experiment_workbench.core.paths import resource_path


def test_resource_path_points_to_repository_root_in_source_mode():
    path = resource_path("scenarios/pilot_v1.json")

    assert path.name == "pilot_v1.json"
    assert path.parent.name == "scenarios"
    assert path.is_file()
