"""Dashboard replay only. Preserve the research adapter and its schema checks."""
import hashlib
import io

import pandas as pd

from src.network_env.v3_forecast_adapter import V3ForecastAdapter

# LF-normalized digest from results/phase15_v3_validation/v3_integrity_check.json.
PREDICTIONS_SHA256 = "dadbfabab2e8ef6e0e15313a9c57af516f8523f0e8e850f29a6160fbac400c5c"


class FrozenReplay(V3ForecastAdapter):
    def _load_artifact(self):
        payload = self._artifact_path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(payload).hexdigest() != PREDICTIONS_SHA256:
            raise ValueError("Frozen V3 prediction digest mismatch")
        checked = super()._load_artifact()
        # The parent reads by path. Ensure it parsed the same data we verified.
        pinned = pd.read_csv(io.BytesIO(payload))
        if not checked.equals(pinned):
            raise ValueError("Replay data changed during verification")
        return checked
