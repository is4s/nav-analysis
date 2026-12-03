#!/usr/bin/env python3
"""
plot_avar.

Plot inputs Allan Variance.
"""

import argparse

import matplotlib.pyplot as plt
from navanalysis.lcm.log_readers import read_time
from navanalysis.timing.calculations import calc_adev, calc_interpolate, calc_wrt_truth
from navanalysis.timing.plots import Plot

plt.rcParams.update({'font.size': 18})


def plot_avar(logfile: str, default: bool):
    """Plots allan variance."""
    UBLOX = '/timestamped/sensor/ublox_ZED_F9T/time'

    TRUTH = None
    if default:
        TRUTH = UBLOX

    log_data = read_time(logfile, read_all=True, truth_channel=TRUTH)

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

    avar_plot = Plot(
        'Allan Variance',
        'tau',
        'Allan Variance',
        legend=channels_to_plot,
        log_plot=True,
    )

    truth_time_data = log_data.data[log_data.truth_channel]
    for channel, offset in zip(channels_to_plot, offsets):
        clk_interp, truth_crop = calc_interpolate(
            log_data.data[channel], truth_time_data
        )
        clk_wrt_truth = calc_wrt_truth(truth_crop, clk_interp, offset, None)
        atau, avar = calc_adev(clk_wrt_truth, variance=True)
        avar_plot.add_data(channel, atau, avar)

    avar_plot.plot()

    plt.show()


def main():
    """Main."""
    parser = argparse.ArgumentParser(description='Plot Allan Variance')
    parser.add_argument('--log', help='Full path to LCM log', type=str)
    parser.add_argument('-d', '--default', help='Default options', action='store_true')
    args = parser.parse_args()
    plot_avar(args.log, args.default)


if __name__ == '__main__':
    main()
