"""Competence-drop trigger: two conditions OR'd, with hysteresis against chatter.

One combined threshold under-fires on sensing loss. Separate tests also tell M3 which
fired, so it can respond differently.
"""
import numpy as np

REASON_NONE = "none"
REASON_VALUE = "value"
REASON_SENSING = "sensing"
REASON_BOTH = "both"


class CompetenceDropTrigger:
    """Fires on distribution shift (value-u over threshold) OR sensing loss
    (observed_fraction below floor), and reports which axis fired."""

    def __init__(self, value_threshold, of_floor=0.4, hysteresis=2):
        self.vthr = value_threshold
        self.of_floor = of_floor
        self.h = hysteresis
        self._up = 0
        self._down = 0
        self.state = False
        self.reason = REASON_NONE

    @classmethod
    def calibrate(cls, id_value_u, value_false_alarm_rate=0.05, of_floor=0.4, hysteresis=2):
        """Calibrate on plain u, so the threshold means "unusual state" whatever the data quality.
        """
        vthr = float(np.quantile(id_value_u, 1.0 - value_false_alarm_rate))
        return cls(vthr, of_floor, hysteresis)

    def update(self, value_u, observed_fraction, external_alert=False):
        """`external_alert` (tsunami tower, met bulletin) counts on the value axis, so M3 sees the
        same four reasons. It fires at once; clearing takes the usual steps.
        """
        v = bool(value_u > self.vthr) or bool(external_alert)
        q = bool(observed_fraction < self.of_floor)
        current = (REASON_BOTH if (v and q)
                   else REASON_VALUE if v
                   else REASON_SENSING if q
                   else REASON_NONE)

        if v or q:
            self._up += 1
            self._down = 0
            if self._up >= self.h or external_alert:
                self.state = True
        else:
            self._down += 1
            self._up = 0
            if self._down >= self.h:
                self.state = False

        # While the trigger is up the reason must not be "none": keep the last one during the
        # clearing steps.
        if self.state:
            self.reason = current if current != REASON_NONE else self.reason
        else:
            self.reason = REASON_NONE
        return self.state, self.reason
