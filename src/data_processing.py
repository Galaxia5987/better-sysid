def slice_and_interpolate_entries(reader, entry_id1, entry_id2, entry_id3, runs):
    """
    Slice and align 3 signals for each run using linear interpolation.
    returns: list of dicts with keys:
      {
        'time': np.array([...]),
        'torque': np.array([...]),
        'position': np.array([...]),
        'velocity': np.array([...])
      }
    """
    # Collect all records once for each entry_id
    sig1 = np.array(
        [(r.timestamp, r.value) for r in reader.records() if r.entry == entry_id1]
    )
    sig2 = np.array(
        [(r.timestamp, r.value) for r in reader.records() if r.entry == entry_id2]
    )
    sig3 = np.array(
        [(r.timestamp, r.value) for r in reader.records() if r.entry == entry_id3]
    )

    # Sort by time
    sig1 = sig1[sig1[:, 0].argsort()]
    sig2 = sig2[sig2[:, 0].argsort()]
    sig3 = sig3[sig3[:, 0].argsort()]

    runs_data = []

    for start_ts, end_ts in runs:
        # slice by time
        s1 = sig1[(sig1[:, 0] >= start_ts) & (sig1[:, 0] <= end_ts)]
        s2 = sig2[(sig2[:, 0] >= start_ts) & (sig2[:, 0] <= end_ts)]
        s3 = sig3[(sig3[:, 0] >= start_ts) & (sig3[:, 0] <= end_ts)]

        if len(s1) == 0 or len(s2) == 0 or len(s3) == 0:
            continue  # skip empty runs

        # pick a common time grid — we’ll use the densest (signal 1 here)
        t_ref = s1[:, 0].astype(float)

        # interpolate other signals onto t_ref
        pos_interp = np.interp(t_ref, s2[:, 0].astype(float), s2[:, 1].astype(float))
        vel_interp = np.interp(t_ref, s3[:, 0].astype(float), s3[:, 1].astype(float))

        run_dict = {
            "time": t_ref,
            "torque": s1[:, 1].astype(float),
            "position": pos_interp,
            "velocity": vel_interp,
        }
        runs_data.append(run_dict)

    return runs_data

def split_log_file(test_state_records):
    """
    test_state_records: list of (timestamp, state_string)
    returns tests dict:
       tests[testName][testState] = list of (start,end)
    """
    tests = {}
    prev_state = None
    cur_runs = None
    last_start_ts = None
    ts = None

    for ts, test_state in test_state_records:
        # track runs of the same state
        if test_state != prev_state:
            if cur_runs is not None and last_start_ts is not None:
                # close previous run
                cur_runs.append((last_start_ts, ts))
            last_start_ts = ts

        prev_state = test_state

        if test_state == "none":
            cur_runs = None
            continue

        # Split "quasistatic-forward" → ("quasistatic","forward")
        if "-" in test_state:
            test_name = test_state.rsplit("-", 1)[0]
        else:
            test_name = test_state

        state_dict = tests.setdefault(test_name, {})
        runs_list = state_dict.setdefault(test_state, [])
        cur_runs = runs_list

    # close the last run if still open
    if cur_runs is not None and last_start_ts is not None and ts is not None:
        cur_runs.append((last_start_ts, ts))

    return tests