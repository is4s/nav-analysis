"""
Calculations.

Functions used to calculate various timing statistics and data.
"""

import allantools
import numpy as np
from navanalysis.lcm.data import ClockTimeFrame, TimeData, TimeDifferenceData
from numpy.typing import NDArray

from .conversions import convert_time_np
from .utils import is_coordinated


def calc_interpolate(
    channel1_data: TimeData, channel2_data: TimeData
) -> tuple[TimeData, TimeData]:
    """
    Linearly interpolate `channel1_data` onto the `channel2_data` times of validity.

    Only `channel2_data` samples whose time of validity falls inside the
    `channel1_data` time span (endpoints inclusive) are kept, so no values are
    extrapolated. Both returned objects are cropped to that same overlap window and
    line up index for index.

    t0 is removed from channel2_data time of validity and
    meas0 is removed from channel1_data.meas before `np.interp` so
    epoch-scale nanoseconds stay exact. Inputs are not modified.

    Assumes both input measurements and time of validity are sorted.

    Args:
        channel1_data (TimeData): Channel to interpolate. `time_of_validity` must be
            sorted ascending.
        channel2_data (TimeData): Channel whose times are interpolated onto (typically
            truth). `time_of_validity` must be sorted ascending.

    Returns:
        tuple[TimeData, TimeData]:
            - interp: `channel1_data` interpolated onto the overlapping `channel2_data`
              times. `meas` is int64 ns; `sigma` is interpolated when populated;
              `error_model_params` and `clock_id` are carried over from
              `channel1_data` unchanged.
            - cropped: `channel2_data` cropped to the same overlap window. `sigma` and
              `error_model_params` are cropped when populated per sample, otherwise
              passed through unchanged.

    Raises:
        TypeError: If either input is TimeDifferenceData.
        ValueError: If `channel2_data` has no samples inside the `channel1_data` span.
    """
    if isinstance(channel1_data, TimeDifferenceData) or isinstance(
        channel2_data, TimeDifferenceData
    ):
        raise TypeError(
            f'Cannot interpolate time-difference data: {channel1_data.label}, {channel2_data.label}'
        )

    new_data = TimeData(channel1_data.label)

    ch1_tov = np.array(channel1_data.time_of_validity, dtype=np.int64)
    ch2_tov = np.array(channel2_data.time_of_validity, dtype=np.int64)

    # search for where to crop
    lo = np.searchsorted(ch2_tov, ch1_tov[0], 'left')
    hi = np.searchsorted(ch2_tov, ch1_tov[-1], 'right')

    if lo == hi:
        raise ValueError(
            f'{channel1_data.label} does not overlap {channel2_data.label}'
        )
    cropped_channel2 = channel2_data.crop(lo, hi)
    # create time vector of truth. Biases are removed in int64 so the values
    # handed to np.interp (which works in float64) are small enough to be exact.
    t0 = cropped_channel2.time_of_validity[0]
    ch2_tov = cropped_channel2.time_of_validity.astype(np.int64) - t0
    ch1_tov -= t0

    # get the measurements of the channel being interpolated
    elapsed_times = np.array(channel1_data.meas, dtype=np.int64)
    meas0 = elapsed_times[0]
    elapsed_times -= meas0

    # interpolate the measurements
    new_data.meas = np.interp(ch2_tov, ch1_tov, elapsed_times).astype(np.int64)
    new_data.meas += meas0

    channel1_sigma: NDArray = np.asarray(channel1_data.sigma)
    if channel1_sigma.shape[0] > 0:
        new_data.sigma = np.interp(ch2_tov, ch1_tov, channel1_sigma)
    # set tov
    new_data.time_of_validity = ch2_tov.astype(np.int64)
    new_data.time_of_validity += t0

    # Carry over metadata from the interpolated channel.
    # Metadata may not contain data that can or should be interpolated. The shape here will likely NOT match
    # the interpolated output data, but is kept in case the user wants to do analysis with it.
    new_data.error_model_params = channel1_data.error_model_params
    new_data.clock_id = channel1_data.clock_id

    return (new_data, cropped_channel2)


def calc_wrt_truth(
    truth_data: TimeData,
    clk_data: TimeData,
    offset: int = 0,
    threshold: int | None = None,
) -> NDArray[np.float64]:
    """
    Calculate the clock error with respect to truth, in nanoseconds.

    Computes `(clk.meas - clk.tov) - (truth.meas - truth.tov)` sample by sample in
    int64. If either input is uncoordinated, the first value is subtracted so the
    result starts at 0. If both are coordinated, the result is converted from the
    clock's frame to the truth's frame. The result is cast to float64 only after it
    is small enough to be exact.

    Args:
        truth_data (TimeData): Truth channel, cropped to the same samples as
            `clk_data` (the second value returned by `calc_interpolate`).
        clk_data (TimeData): Clock channel interpolated onto truth (the first value
            returned by `calc_interpolate`).
        offset (int): Nanoseconds to subtract from the result as a fixed bias.
            Defaults to 0.
        threshold (int, optional): Values whose magnitude exceeds this many
            nanoseconds are set to NaN. Defaults to None (no thresholding).

    Returns:
        NDArray[np.float64]: Clock minus truth in nanoseconds, one value per sample.
            Contains NaN only where `threshold` was exceeded.

    Raises:
        ValueError: If both inputs are coordinated but either lacks a single clock
            frame.
    """
    # All arithmetic stays in int64
    clk_min_ref = np.asarray(clk_data.meas, dtype=np.int64) - np.asarray(
        clk_data.time_of_validity, dtype=np.int64
    )
    truth_min_ref = np.asarray(truth_data.meas, dtype=np.int64) - np.asarray(
        truth_data.time_of_validity, dtype=np.int64
    )
    clk_min_truth = clk_min_ref - truth_min_ref

    # If we are an uncoordinated clock, we want to remove the initial bias
    # so that the data starts at 0 and stays around 0. We don't really care
    # what the offset between clk and truth is, but how the clk behaves.
    # Edge case: need to check for if truth_data is coordinated. Sometimes, you may
    # pass a coordinated pulse, that hasn't been paired with a TOD. No, TOD means clk_id
    # hasn't been set, so it is labeled as uncoordinated. In this case, treat as uncoordinated
    if not is_coordinated(clk_data) or not is_coordinated(truth_data):
        value = clk_min_truth[0]

        # subtract from entire array.
        # should be close to zero. Future case to float64 should be valid.
        clk_min_truth -= value

    else:
        # Coordinated measurements must each describe one absolute clock frame.
        if isinstance(clk_data, TimeDifferenceData) or isinstance(
            truth_data, TimeDifferenceData
        ):
            raise ValueError(
                'Coordinated clock comparison requires exactly one clock frame ID per input'
            )

        # Grab the Clock Enum
        from_frame = clk_data.clock_id
        to_frame = truth_data.clock_id
        assert isinstance(from_frame, ClockTimeFrame)
        assert isinstance(to_frame, ClockTimeFrame)
        print(f'Convert {clk_data.label} from {from_frame.name} to {to_frame.name}')

        # Convert coordinated to truth frame
        clk_min_truth = convert_time_np(clk_min_truth, from_frame, to_frame)
        print(f'Estimated bias of {clk_data.label} wrt truth: {np.mean(clk_min_truth)}')

    # Additional offset if needed.
    if offset != 0:
        clk_min_truth -= offset  # int64

    clk_min_truth = clk_min_truth.astype(np.float64)

    if threshold is not None:
        # mainly used if we know there are large jumps that we don't want to see
        clk_min_truth[np.abs(clk_min_truth) > threshold] = np.nan
        # if all data is above threshold, print warning.
        if all(np.isnan(clk_min_truth)):
            print(f'WARNING: All values of clk-truth are NaN for {clk_data.label}')

    return clk_min_truth


def calc_h0_component(taus: np.ndarray, h0: float) -> np.ndarray:
    """
    Calc h0 component.

    Calculate the h0 component given h_0 parameter and taus to compute at
    Args:
        taus (np.ndarray): Taus to compute at
        h0 (float): h0 parameter

    Returns:
        np.ndarray: h0 component
    """
    return h0 / (2 * taus)


def calc_hneg2_component(taus: np.ndarray, hneg2: float) -> np.ndarray:
    """
    Calc hneg2 component.

    Calculate the h_-2 component given h_-2 parameter and taus to compute at.

    Args:
        taus (np.ndarray): Taus to compute at
        hneg2 (float): h_-2 parameter

    Returns:
        np.ndarray: h_-2 component
    """
    return (2 / 3) * np.power(np.pi, 2) * hneg2 * taus


def calc_h0_from_q1(q1: float) -> float:
    """Calc h0 from q1."""
    return 2 * q1


def calc_q1_from_h0(h0: float) -> float:
    """Calc q1 from h0."""
    return h0 / 2


def calc_hneg2_from_q2(q2: float) -> float:
    """Calc hneg2 from q2."""
    return q2 / (2 * np.pi**2)


def calc_q2_from_hneg2(hneg2: float) -> float:
    """Calc q2 from hneg2."""
    return hneg2 * 2 * np.pi**2


def calc_adev(
    clock_data: NDArray, taus: NDArray = np.logspace(0, 6, 120), variance: bool = False
) -> tuple[NDArray, NDArray]:
    """
    calc_adev.

    Computes the overlapping allan deviation (or variance) of input clock_data.

    Args :
        - clock_data (TimeData): Timing data to compute ADEV of. Assumes clock_data is already w.r.t truth
        - taus (NDArray): Taus to compute ADEV at. Defaults to logspace
        - variance (bool): Whether to return variance
    Returns :
        - tuple[NDArray, NDArray]: Returns taus that ADEV was computed at and ADEV values
    """
    # remove NaNs from array, only works if NaNs are on the ends. If in the middle, this will skew the AVAR statistic since
    # dt is no longer 1.
    clock_data = clock_data[~np.isnan(clock_data)]
    atau, adev, _, __ = allantools.oadev(clock_data, 1, 'phase', taus=taus)
    if variance:
        return atau, adev**2
    return atau, adev
