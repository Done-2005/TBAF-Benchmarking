import json, copy, pytest
from run_002_impl.run002_config import validate_config, ConfigError, unresolved_fields
from run_002_impl.tests.helpers import cfg


def test_valid_config_passes_with_pending_markers():
    c = cfg()
    validate_config(c, allow_pending_prelaunch=True, for_execution=False)
    assert unresolved_fields(c)


def test_missing_required_field_rejected():
    c = cfg(); del c["schedules"]
    with pytest.raises(ConfigError):
        validate_config(c)


def test_invalid_primary_mode_mapping_rejected():
    c = cfg(); c["primary_mode_by_cell_class"]["micro"] = "FRESH_PROCESS_WARM"
    with pytest.raises(ConfigError):
        validate_config(c)


def test_invalid_alternate_policy_rejected():
    c = cfg(); c["alternate_variant_policy"] = "MAYBE_POOL"
    with pytest.raises(ConfigError):
        validate_config(c)


def test_run_001_contamination_rejected():
    c = cfg(); c["notes"] = "from run_001"
    with pytest.raises(ConfigError):
        validate_config(c)


def test_unresolved_prelaunch_rejected_for_execution():
    c = cfg()
    with pytest.raises(ConfigError):
        validate_config(c, allow_pending_prelaunch=False, for_execution=True)


def test_resolved_numeric_fields_accepted():
    c = cfg()
    c["fields"].update({
        "probe_interval_n": 2,
        "r_max": 10,
        "wall_time_cap_s": 30,
        "B_micro_meso": 20,
        "B_large": 30,
        "seed_A": 1,
        "seed_B": 2,
        "washout_duration_s": 5,
        "k_values": {"micro": 1},
        "unit_budget": {"micro": 100},
    })
    validate_config(c, allow_pending_prelaunch=False, for_execution=True)
    assert unresolved_fields(c) == []
