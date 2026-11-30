"""Step-scan motion primitives: initialize, compute positions, and move."""

import logging

import slac_measurements.utils

_WIRE_TOLERANCE = 250  # microns
_WIRE_RETRACT_WAIT = 2  # seconds
_MOVE_TIMEOUT_MARGIN = 1.25
_MOVE_TIMEOUT_MIN_EXTRA_S = 10.0

logger = logging.getLogger(__name__)


def initialize_step_with_retry(device, logger=logger, max_attempts=3):
    """Initialize wire for step scan mode with retries until enabled.

    initialize is idempotent — skip if wire is already enabled.
    """
    if device.enabled:
        logger.info("%s is already enabled.", device.name)
        return

    for attempt in range(1, max_attempts + 1):
        logger.info(
            "Initializing %s for step scan (Attempt %s/%s)...",
            device.name,
            attempt,
            max_attempts,
        )
        device.initialize()

        if slac_measurements.utils.wait_until(lambda: device.enabled):
            logger.info("%s initialized (enabled is True).", device.name)
            return

        logger.warning("%s did not enable - retrying...", device.name)

    raise RuntimeError(
        f"Failed to initialize {device.name} after {max_attempts} attempts."
    )


def get_step_positions(device):
    """Return sorted inner and outer positions for active profiles."""
    positions = []
    for profile in device.active_profiles():
        for mode in ["inner", "outer"]:
            positions.append(getattr(device, f"{profile}_wire_{mode}"))
    return sorted(positions)


def move_to_step_position(
    device,
    logger=logger,
    *,
    position,
    position_index,
    total_positions,
    positions,
    record_rate=None,
):
    """Move wire to a step position and wait for arrival.

    ``record_rate`` is the rate (Hz) shots are recorded at; it sets the
    data-taking speed. Buffered callers should pass the collection's
    ``_wire_rate()`` so the speed matches the buffer sizing. Defaults to
    ``device.beam_rate`` (correct only when no rate mask applies).
    """

    def calculate_speed():
        if position_index % 2 == 0:
            return int(device.speed_max)
        rate = device.beam_rate if record_rate is None else record_rate
        position_delta = positions[position_index] - positions[position_index - 1]
        speed = (position_delta / device.scan_pulses) * rate
        return int(speed)

    logger.info(
        "Moving wire to %s (step %s/%s)...",
        position,
        position_index + 1,
        total_positions,
    )

    speed = calculate_speed()
    # The IOC clamps commanded speed to speed_max; time the move at the speed
    # the motor will actually run.
    timeout_s = _move_timeout_s(
        abs(position - device.motor_rbv), min(speed, device.speed_max)
    )

    device.speed = speed
    device.motor = position

    if not slac_measurements.utils.wait_until(
        lambda: abs(device.motor_rbv - position) < _WIRE_TOLERANCE,
        timeout=timeout_s,
    ):
        raise RuntimeError(
            f"{device.name} did not reach position {position} after {timeout_s:.1f}s."
        )


def _move_timeout_s(distance, speed) -> float:
    """Timeout (s) for a move of ``distance`` um at ``speed`` um/s.

    Data-taking moves last ``scan_pulses / rate`` s (11.7 s for 350 pulses
    at 30 Hz), so a fixed timeout is not enough at low rates.

    A non-positive speed (e.g. beamless step test with beam_rate 0, where the
    IOC sets the actual speed) has no expected duration; use the 10 s default.
    """
    if speed <= 0:
        return _MOVE_TIMEOUT_MIN_EXTRA_S
    expected_s = distance / speed
    return max(
        _MOVE_TIMEOUT_MARGIN * expected_s,
        expected_s + _MOVE_TIMEOUT_MIN_EXTRA_S,
    )
