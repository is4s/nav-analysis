"""Conversions between coordinated time frames."""

import numpy as np
from navanalysis.lcm.data import ClockTimeFrame, TimeData, TimeDifferenceData
from numpy.typing import NDArray

# Biases
# UTC has leap seconds, this is subject to change
TAI_TO_UTC = -37000000000
UTC_TO_TAI = -TAI_TO_UTC

# GLONASS
# GLO tracks UTC + 3Hr (Moscow time)
GLO_TO_TAI = -(10800000000000 - 37000000000)
TAI_TO_GLO = -GLO_TO_TAI

# GPS  continuous, monotonic timescale
GPS_TO_TAI = 19000000000
TAI_TO_GPS = -GPS_TO_TAI

# Continuous, monotonic timescale
GAL_TO_TAI = 19000000000
TAI_TO_GAL = -GAL_TO_TAI

# Beidou is continuous atomic timescale
BEI_TO_TAI = 33000000000
TAI_TO_BEI = -BEI_TO_TAI


_FRAME_TO_TAI_OFFSET: dict[ClockTimeFrame, int] = {
    ClockTimeFrame.TAI: 0,
    ClockTimeFrame.UTC: UTC_TO_TAI,
    ClockTimeFrame.GPSSystemTime: GPS_TO_TAI,
    ClockTimeFrame.GALSystemTime: GAL_TO_TAI,
    ClockTimeFrame.BEISystemTime: BEI_TO_TAI,
    ClockTimeFrame.GLOSystemTime: GLO_TO_TAI,
}


def _get_frame_offset(frame: ClockTimeFrame) -> int:
    """Return a frame's offset from TAI."""
    try:
        return _FRAME_TO_TAI_OFFSET[frame]
    except KeyError as error:
        raise ValueError(f'Unsupported frame: {frame.name}') from error


def convert_time_np(
    time_data: NDArray[np.int64], from_frame: ClockTimeFrame, to_frame: ClockTimeFrame
) -> NDArray[np.int64]:
    # Ensure that both frames are coordinated (only coordinated frames have a TAI offset)
    if from_frame not in _FRAME_TO_TAI_OFFSET:
        raise ValueError(f'Cannot convert from uncoordinated frame: {from_frame.name}')

    if to_frame not in _FRAME_TO_TAI_OFFSET:
        raise ValueError(f'Cannot convert to uncoordinated frame: {to_frame.name}')

    # If already in target frame, return a copy.
    if from_frame == to_frame:
        return time_data.copy()

    return (
        np.array(time_data)
        + _FRAME_TO_TAI_OFFSET[from_frame]
        - _FRAME_TO_TAI_OFFSET[to_frame]
    )


def convert_time(time_data: TimeData, to_frame: ClockTimeFrame) -> TimeData:
    """
    Convert time measurements from one clock frame to another.

    Args:
        time_data: TimeData object with measurements to convert
        to_frame: Target ClockTimeFrame to convert to

    Returns:
        New TimeData object with converted measurements

    Raises:
        ValueError: If the data is a time difference or either frame is uncoordinated
    """
    from_frame = time_data.clock_id
    if isinstance(time_data, TimeDifferenceData):
        raise ValueError(f'Cannot convert time-difference data: {time_data.label}')

    converted_meas = convert_time_np(
        np.asarray(time_data.meas, dtype=np.int64), from_frame, to_frame
    )

    # Create new TimeData object with converted measurements
    converted_data = TimeData(time_data.label)
    converted_data.time_of_validity = time_data.time_of_validity.copy()
    converted_data.meas = converted_meas
    converted_data.sigma = time_data.sigma.copy()
    converted_data.error_model_params = time_data.error_model_params.copy()
    converted_data.clock_id = to_frame

    return converted_data
