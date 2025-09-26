from wpiutil.log import DataLogReader

from src.data_processing import slice_and_interpolate_entries, split_log_file


def build_test_data(filename, voltage_entry_id, position_entry_id, velocity_entry_id):
    reader = DataLogReader(filename)

    test_state_entry = next(
        e for e in reader.entries if e.name.endswith("Test State")
    )

    test_state_records = [
        (r.timestamp, r.value)  # record.value is the string state
        for r in reader.records()
        if r.entry == test_state_entry.entry
    ]

    tests = split_log_file(test_state_records)

    all_data = {}

    for test_name, state_dict in tests.items():
        for state_name, run_list in state_dict.items():
            aligned_runs = slice_and_interpolate_entries(
                reader,
                voltage_entry_id,
                position_entry_id,
                velocity_entry_id,
                run_list,
            )

            all_data[state_name] = aligned_runs

    return all_data