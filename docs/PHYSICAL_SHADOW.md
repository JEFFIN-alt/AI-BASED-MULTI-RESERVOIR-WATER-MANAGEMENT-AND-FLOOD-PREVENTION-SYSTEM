# Four-tank bench work, increment 1

This branch verifies dashboard replay at first load and adds an offline depth screen.
It never opens a COM port, accepts control commands or writes to hardware. Existing simulation gates have no physical authority.
Use Python 3.11 or newer at the repository root. The audit and example use only the standard library.

```powershell
python scripts/audit_physical_readiness.py
Get-Content examples/physical_shadow.jsonl | python -m src.hardware.shadow --example
python -m pytest -q tests/test_physical_shadow.py
python -m pytest -q tests/test_replay_boundary.py tests/test_v3_forecast_adapter.py
```

The replay tests require the simulation dependencies. Browser tests additionally need Playwright and Chromium.
The frozen CSV is read into the dashboard once per process. Restart after any file or environment change.
The dashboard rejects an unexpected digest, including a schema-compatible edit. The separate research adapter remains unchanged.

## Reading the two example rows

Both examples use a synthetic 200 mm empty distance and 80 mm distance at overflow.
A stays at 75% of depth. B changes from 42% to 80%. The first row requests A release.
The second vetoes A and requests B release because C has space. These are demand flags only.
The example ignores transit, outflow bounds and actuator motion. Never translate flags into servo positions.

Recording v1 is ASCII JSON, one LF-terminated object per line, at most 384 bytes including the terminator.
The four-channel arrays use A, B, C, D order. boot is a 16-digit lowercase hex session ID.
seq advances by one, ms is monotonic device uptime and age_ms is per-channel age at transmission.
mm is filtered sensor distance. sump_ok must be true and the integer faults bitmap must be zero.
A fault latches for the recording. Depth thresholds are illustrative, with hysteresis at 65/50%,
receiver veto at 75% and high-high at 90%. Timing checks apply only to recorded device time.
No wall-clock watchdog, CRC or host freshness check exists in this offline reader.

## Before powered operation

Measure container volume curves, sensor errors, pump flow at lift, current peaks and gate discharge at several heads.
Prove a passive route from every overflow to the sump with all controlled gates shut.
Add a separate local safety state machine, independent motor cut-off, bounded session-bound
command exchange with error detection, stale-sample and actuator leases, then dry-run with outputs disconnected.
Real actuation and physical MPC remain future work. Never treat a PWM acknowledgement as shaft feedback.
