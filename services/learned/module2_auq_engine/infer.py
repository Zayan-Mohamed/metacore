"""The runtime consumer: what M3 calls, one state at a time.

    from infer import OnnxAUQ
    auq = OnnxAUQ.load()
    auq.calibrate(id_features)
    auq.score(state.node_features[0], state.quality.observed_fraction)

The ONNX graph gives evidence only. Normalisation, u = K/S, the quality discount, the
trigger and the M2->M3 message live here. Needs the `onnx` extra (imported lazily).
"""

import json
from pathlib import Path

import numpy as np
import yaml
from contract import build_output
from sanitize import sanitize_state
from trigger import REASON_BOTH, REASON_SENSING, REASON_VALUE, CompetenceDropTrigger

HERE = Path(__file__).parent
MODEL_PATH = HERE / "edl.onnx"
CARD_PATH = HERE / "edl.onnx.json"


class OnnxAUQ:
    """Batch-1 scoring against the exported evidence graph."""

    def __init__(self, session, card, of_floor, hysteresis, value_threshold=None):
        self._session = session
        self.card = card
        self.mu = np.asarray(card["normalisation"]["mean"], dtype=np.float32)
        self.sd = np.asarray(card["normalisation"]["std"], dtype=np.float32)
        self.k = int(card["architecture"]["classes"])
        self.feature_names = list(card["architecture"]["feature_names"])
        self.of_floor = of_floor
        self.hysteresis = hysteresis
        self.value_threshold = value_threshold
        self._trigger = None

    @classmethod
    def load(cls, model_path=MODEL_PATH, card_path=CARD_PATH, value_threshold=None):
        import onnxruntime as ort

        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} not found; run `python export_onnx.py`")
        with open(HERE / "config.yaml") as fh:
            cfg = yaml.safe_load(fh)
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        card = json.loads(Path(card_path).read_text())
        auq = cls(session, card, cfg["trigger"]["observed_fraction_floor"],
                  cfg["trigger"]["hysteresis"], value_threshold)
        auq._reset_trigger()
        return auq

    def _reset_trigger(self):
        self._trigger = CompetenceDropTrigger(
            self.value_threshold if self.value_threshold is not None else float("inf"),
            self.of_floor, self.hysteresis)

    # ------------------------------------------------------------------ core

    def evidence(self, features):
        """One state's raw features -> evidence. Requires the full 28-wide input."""
        x = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if x.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} features {self.feature_names}, "
                f"got {x.shape[1]}")
        return self._session.run(None, {"state": (x - self.mu)/self.sd})[0]

    def uncertainty(self, evidence, observed_fraction=1.0):
        """(value_u, quality_adjusted_u, class_probabilities); NumPy mirror of edl.py."""
        total = float(evidence.sum())
        alpha = evidence + 1.0
        probs = (alpha/alpha.sum())[0]
        value_u = self.k/(total + self.k)
        adjusted_u = self.k/(total*float(observed_fraction) + self.k)
        return value_u, adjusted_u, probs

    def calibrate(self, id_features, value_false_alarm_rate=0.05):
        """Fit the value threshold on plain value-u over in-distribution states.

        Quality-independent by construction -- see CompetenceDropTrigger.calibrate.
        """
        value_u = np.array([self.uncertainty(self.evidence(f))[0] for f in id_features])
        trig = CompetenceDropTrigger.calibrate(
            value_u, value_false_alarm_rate, self.of_floor, self.hysteresis)
        self.value_threshold = trig.vthr
        self._reset_trigger()
        return self.value_threshold

    def score(self, features, observed_fraction, aleatoric_proxy=0.0, external_alert=False):
        """One state in, one M2Output out. Stateful: the trigger debounces across calls."""
        if self.value_threshold is None:
            raise RuntimeError("call calibrate() or pass value_threshold= before scoring")
        value_u, adjusted_u, probs = self.uncertainty(self.evidence(features),
                                                      observed_fraction)
        fired, reason = self._trigger.update(value_u, observed_fraction, external_alert)
        return build_output(adjusted_u, probs, aleatoric_proxy, fired,
                            observed_fraction, reason)

    def score_state(self, features, quality_mask=None, aleatoric_proxy=0.0,
                    external_alert=False):
        """Score anything, never raise.

        Derives `observed_fraction` from the quality mask and repairs bad input. An unreadable
        state gets maximum uncertainty and a fired trigger. The message format is unchanged.
        """
        if self.value_threshold is None:
            raise RuntimeError("call calibrate() or pass value_threshold= before scoring")

        clean = sanitize_state(features, quality_mask)
        of = clean.observed_fraction
        value_u, adjusted_u, probs = self.uncertainty(self.evidence(clean.features), of)
        fired, reason = self._trigger.update(value_u, of, external_alert)

        if not clean.ok:
            # The reading is not evidence about anything. Escalate whatever f came to.
            fired = True
            reason = REASON_BOTH if reason in (REASON_VALUE, REASON_BOTH) else REASON_SENSING
            adjusted_u = 1.0

        return build_output(adjusted_u, probs, aleatoric_proxy, fired, of, reason)

    def reset(self):
        """Clear the trigger's hysteresis state between episodes."""
        self._reset_trigger()
