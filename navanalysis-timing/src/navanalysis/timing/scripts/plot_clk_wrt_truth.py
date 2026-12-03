#!/usr/bin/env python3
"""
plot_clk_wrt_truth.

Plot input TimeData with respect to a truth source.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from navanalysis.lcm.data import LogData, TimeData
from navanalysis.lcm.log_readers import read_time
from navanalysis.timing.calculations import calc_interpolate, calc_wrt_truth
from navanalysis.timing.plots import Plot

plt.rcParams.update({'font.size': 18})


def plot_wrt_truth(logfile: str, default: bool):
    """Plots clocks with respect to truth channel."""
    UBLOX = '/timestamped/sensor/ublox_ZED_F9T/time'

    TRUTH = None
    DYNAMIC = False
    if default:
        TRUTH = UBLOX
    else:
        opt = input('Plot with dynamic labels? [y/n]: ')
        if opt.lower() == 'y':
            DYNAMIC = True

    log_data: LogData = read_time(logfile, read_all=True, truth_channel=TRUTH)

    channels_to_plot = []
    if default:
        for channel in log_data.data:
            if channel == log_data.truth_channel:
                continue
            if 'tdac' in channel:
                continue
            if '/timestamped/' in channel:
                channels_to_plot.append(channel)
    else:
        for channel in log_data.data:
            choice = input(f'Found Channel {channel}. Plot? [y/n]: ')
            if choice.lower() == 'y':
                channels_to_plot.append(channel)

    offsets = []
    for channel in channels_to_plot:
        # TODO: Add functionality to look at clk id of TimeData to determine offset from truth
        #      for now, set all to 0. Will likely have to make a standard such as "convert truth to TAI always."
        if default:
            offsets.append(0)
        else:
            offsets.append(int(input(f'Enter additional offset in ns for {channel}: ')))

    wrt_truth_plot = Plot(
        'Clocks w.r.t Truth',
        'Time [UTC]',
        'clk-truth [ns]',
        legend=channels_to_plot,
        dynamic_legend=DYNAMIC,
        datetime_x_axis=True,
    )

    truth_time_data: TimeData = log_data.data[log_data.truth_channel]
    for channel, offset in zip(channels_to_plot, offsets):
        clk_interp, truth_crop = calc_interpolate(
            log_data.data[channel], truth_time_data
        )
        clk_wrt_truth = calc_wrt_truth(truth_crop, clk_interp, offset, None)
        wrt_truth_plot.add_data(
            channel,
            np.array(truth_crop.meas) // 1e9,
            clk_wrt_truth,
            is_scatter=False,
        )

    wrt_truth_plot.plot()
    plt.show()


def main():
    """Main."""
    parser = argparse.ArgumentParser(
        description='Plot input measurements w.r.t truth channel'
    )
    parser.add_argument('--log', help='Full path to LCM log', type=str)
    parser.add_argument('-d', '--default', help='Default options', action='store_true')
    args = parser.parse_args()
    plot_wrt_truth(args.log, args.default)


if __name__ == '__main__':
    main()
