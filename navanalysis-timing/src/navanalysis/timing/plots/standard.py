"""Standard timing plots."""

from datetime import datetime, timezone

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from navanalysis.lcm.data import TimeData
from navanalysis.timing.calculations import calc_adev, calc_interpolate, calc_wrt_truth


def plot_wrt_truth(
    truth_data: TimeData,
    input_data: list[TimeData] | TimeData,
    offsets: list[int] | None = None,
    threshold: int | None = None,
) -> None:
    """Plot inputs wrt truth."""
    if isinstance(input_data, TimeData):
        input_data = [input_data]
    if offsets is None:
        offsets = [0] * len(input_data)
    plt.figure()
    plt.title(f'Input Data w.r.t Truth ({truth_data.label})')
    plt.xlabel('Time [UTC]')
    plt.ylabel('clk-truth [ns]')
    for time_data, offset in zip(input_data, offsets, strict=True):
        clk_interp, truth_crop = calc_interpolate(time_data, truth_data)
        clk_wrt_truth = calc_wrt_truth(truth_crop, clk_interp, offset, threshold)
        # x-axis comes from the cropped truth so it matches this channel's overlap
        log_times = (np.asarray(truth_crop.meas) // 1_000_000_000).astype(np.int64)
        times = [datetime.fromtimestamp(secs, timezone.utc) for secs in log_times]
        plt.plot(times, clk_wrt_truth, label=f'{time_data.label}')  # ty: ignore[invalid-argument-type]

    plt.legend()
    plt.grid(True)
    plt.gcf().axes[0].yaxis.get_major_formatter().set_scientific(False)  # ty: ignore[missing-attribute]
    plt.gcf().axes[0].yaxis.get_major_formatter().set_useOffset(False)  # ty: ignore[missing-attribute]
    plt.gca().xaxis.set_major_locator(MaxNLocator(8))
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M:%S'))


def plot_time_difference_measurements(
    truth_data: TimeData,
    input_data: list[TimeData],
) -> None:
    """Plot channels with time difference measurements."""
    plt.figure(figsize=(25, 25))
    plt.xlabel('Time [UTC]')
    plt.ylabel('Time Difference [ns]')

    for time_data in input_data:
        data = time_data.meas
        times = np.interp(
            time_data.time_of_validity,
            truth_data.time_of_validity,
            truth_data.meas,
        )
        times = np.array(
            [datetime.fromtimestamp(ts // 1e9, timezone.utc) for ts in times]
        )

        plt.scatter(times, data, label=time_data.label)

    plt.grid(True, which='both')
    plt.gcf().axes[0].yaxis.get_major_formatter().set_scientific(False)  # ty: ignore[missing-attribute]
    plt.gcf().axes[0].yaxis.get_major_formatter().set_useOffset(False)  # ty: ignore[missing-attribute]
    plt.gca().xaxis.set_major_locator(MaxNLocator(7))
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M:%S'))


def plot_adev(
    truth_data: TimeData,
    input_data: list[TimeData],
    taus: np.ndarray = np.logspace(0, 6, 120),
    variance: bool = False,
):
    """Plots the overlapping Allan Deviation of TimeData named in `channels`."""
    plt.figure()
    plt.title('OADEV')
    for time_data in input_data:
        clk_interp, truth_crop = calc_interpolate(time_data, truth_data)
        clk_wrt_tr = calc_wrt_truth(truth_crop, clk_interp, 0)
        ataus, adevs = calc_adev(clk_wrt_tr, taus, variance=False)
        plt.loglog(ataus, adevs, label=f'{time_data.label}')
    plt.legend()
    plt.xlabel('Tau [s]')
    plt.ylabel('Allan Deviation')
    plt.grid(True, which='both')

    if variance:
        plt.figure()
        plt.title('OAVAR')
        for time_data in input_data:
            clk_interp, truth_crop = calc_interpolate(time_data, truth_data)
            clk_wrt_tr = calc_wrt_truth(truth_crop, clk_interp, 0)
            ataus, avars = calc_adev(clk_wrt_tr, taus, variance=True)
            plt.loglog(ataus, avars, label=f'{time_data.label}')

        plt.legend()
        plt.xlabel('Tau [s]')
        plt.ylabel('Allan Variance')
        plt.grid(True, which='both')


def plot_filter_states(
    truth_data: TimeData,
    state_data: list[TimeData],
    titles: list[str],
    labels: list[str],
) -> None:
    """Create figures that shows all states of the filter. With +/- 1 sigma shown."""
    truth_tod = truth_data.meas
    truth_ref = truth_data.time_of_validity
    for state, title, label in zip(state_data, titles, labels, strict=True):
        plt.figure(figsize=(25, 25))
        plt.title(f'{title}')
        plt.xlabel('Time [UTC]')
        plt.ylabel(f'{label}')
        state_meas = np.asarray(state.meas)
        sigma = np.asarray(state.sigma)

        if np.all(np.isnan(sigma)):
            print(f'All sigma NaN - {state.label}')

        times = np.interp(state.time_of_validity, truth_ref, truth_tod)
        times = np.array(
            [datetime.fromtimestamp(ts // 1e9, timezone.utc) for ts in times]
        )

        plt.plot(times, state_meas, 'k', label=f'{label}')
        plt.plot(times, state_meas + sigma, 'r--', label='+/- 1 Sigma')
        plt.plot(times, state_meas - sigma, 'r--')
        plt.legend()
        plt.gcf().axes[0].yaxis.get_major_formatter().set_scientific(False)  # ty: ignore[missing-attribute]
        plt.gcf().axes[0].yaxis.get_major_formatter().set_useOffset(False)  # ty: ignore[missing-attribute]
        plt.gca().xaxis.set_major_locator(MaxNLocator(8))
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M:%S'))


def plot_filter_error(
    truth_data: TimeData,
    filter_solution: TimeData,
    offset: int = 37000000000,
    units: str = 'ns',
    sigma_mult: int = 1,
    save: bool = False,
) -> None:
    """Create a figure that shows the filter estimate with +/- sigma bounds."""
    solution_interp, truth_crop = calc_interpolate(filter_solution, truth_data)
    solution_wrt_truth = calc_wrt_truth(truth_crop, solution_interp, offset)

    lab = 'Filter Error'
    if offset != 0:
        lab = f'Filter Error (offset={offset})'

    times = np.array(
        [datetime.fromtimestamp(ts // 1e9, timezone.utc) for ts in truth_crop.meas]
    )
    # Step 6: Plot
    plt.figure(figsize=(25, 25))
    plt.title(f'Filter Solution w.r.t Truth')
    plt.xlabel('Time [UTC]')
    plt.ylabel(f'Filter Error [{units}]')
    plt.plot(times, solution_wrt_truth, 'k', label=lab)
    plt.plot(
        times,
        np.asarray(solution_interp.sigma) * sigma_mult * 1e9,
        'r--',
        label=f'+/- {sigma_mult} Sigma',
    )
    plt.plot(times, -np.asarray(solution_interp.sigma) * sigma_mult * 1e9, 'r--')
    plt.legend()
    plt.gcf().axes[0].yaxis.get_major_formatter().set_scientific(False)  # ty: ignore[missing-attribute]
    plt.gcf().axes[0].yaxis.get_major_formatter().set_useOffset(False)  # ty: ignore[missing-attribute]
    plt.gca().xaxis.set_major_locator(MaxNLocator(8))
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M:%S'))
