#!/usr/bin/env python3
"""
plot_timing_filter.

Plot timing filter error relative to a truth source.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from navanalysis.lcm.data import LogData, TimeData
from navanalysis.lcm.log_readers import read_time
from navanalysis.timing.calculations import calc_interpolate, calc_wrt_truth
from navanalysis.timing.plots import Plot

plt.rcParams.update({'font.size': 18})


def plot_timing_filter_error(logfile: str, default: bool):
    """Plot timing filter error and one-sigma uncertainty relative to truth."""
    ublox = '/timestamped/sensor/ublox_ZED_F9T/time'

    truth_channel = None
    dynamic_legend = False
    if default:
        truth_channel = ublox
    else:
        opt = input('Plot with dynamic labels? [y/n]: ')
        if opt.lower() == 'y':
            dynamic_legend = True

    log_data: LogData = read_time(logfile, read_all=True, truth_channel=truth_channel)

    channels_to_plot = []
    if default:
        channels_to_plot.append('/solution/pntos/time')
    else:
        for channel in log_data.data:
            choice = input(f'Found Channel {channel}. Plot? [y/n]: ')
            if choice.lower() == 'y':
                channels_to_plot.append(channel)

    offsets = []
    for channel in channels_to_plot:
        if default:
            offsets.append(0)
        else:
            offsets.append(int(input(f'Enter additional offset in ns for {channel}: ')))

    timing_filter_error_plot = Plot(
        'Timing Filter Error w.r.t. Truth',
        'Time [UTC]',
        'Timing Filter Error [ns]',
        legend=channels_to_plot,
        dynamic_legend=dynamic_legend,
        datetime_x_axis=True,
    )

    truth_time_data: TimeData = log_data.data[log_data.truth_channel]
    for channel, offset in zip(channels_to_plot, offsets):
        filter_interp, truth_crop = calc_interpolate(
            log_data.data[channel], truth_time_data
        )
        filter_error = calc_wrt_truth(truth_crop, filter_interp, offset, None)
        timing_filter_error_plot.add_data(
            channel,
            np.array(truth_crop.meas) // 1e9,
            filter_error,
            is_scatter=False,
        )
        timing_filter_error_plot.add_data(
            label=f'{channel} +/- 1 Sigma',
            x=np.array(truth_crop.meas) / 1e9,
            y=np.asarray(filter_interp.sigma) * 1e9,
            is_scatter=False,
            color='r',
        )
        timing_filter_error_plot.add_data(
            label='_nolegend_',
            x=np.array(truth_crop.meas) / 1e9,
            y=-np.asarray(filter_interp.sigma) * 1e9,
            is_scatter=False,
            color='r',
        )

    timing_filter_error_plot.plot()
    plt.show()


def plot_wrt_truth(logfile: str, default: bool):
    """Backward-compatible alias for :func:`plot_timing_filter_error`."""
    return plot_timing_filter_error(logfile, default)


def main():
    """Parse command-line arguments and plot timing filter error."""
    parser = argparse.ArgumentParser(
        description='Plot timing filter error relative to a truth channel'
    )
    parser.add_argument('--log', help='Full path to LCM log', type=str)
    parser.add_argument('-d', '--default', help='Default options', action='store_true')
    args = parser.parse_args()
    plot_timing_filter_error(args.log, args.default)


if __name__ == '__main__':
    main()
