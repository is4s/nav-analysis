#!/usr/bin/env python3
"""
plot_input_wrt_ref.

Plot input TimeData with respect to a reference source.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from navanalysis.lcm.data import LogData, TimeData
from navanalysis.lcm.log_readers import read_time
from navanalysis.timing.calculations import calc_interpolate
from navanalysis.timing.plots import Plot

plt.rcParams.update({'font.size': 18})


def plot_wrt_ref(logfile: str, default: bool):
    """Plots input clocks with respect to reference channel."""
    UBLOX = '/timestamped/sensor/ublox_ZED_F9T/time'

    TRUTH = None
    if default:
        TRUTH = UBLOX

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

    clk_min_ref_plot = Plot(
        'Inputs w.r.t Reference',
        'Time [UTC]',
        'clk-ref [ns]',
        legend=channels_to_plot,
        dynamic_legend=True,
        datetime_x_axis=True,
    )

    truth_time_data: TimeData = log_data.data[log_data.truth_channel]
    for channel in channels_to_plot:
        # interpolate to truth time so we can plot X axis in UTC
        clk_interp, truth_crop = calc_interpolate(
            log_data.data[channel], truth_time_data
        )
        # Calculate the clk-ref measurement
        clk_interp_min_ref = np.array(clk_interp.meas) - np.array(
            clk_interp.time_of_validity
        )

        # remove large initial bias
        clk_interp_min_ref -= clk_interp_min_ref[0]

        # add data to plot
        clk_min_ref_plot.add_data(
            channel,
            np.array(truth_crop.meas) / 1e9,
            clk_interp_min_ref,
            is_scatter=False,
        )

    # plot
    clk_min_ref_plot.plot()
    plt.show()


def main():
    """Main."""
    parser = argparse.ArgumentParser(
        description='Plot input measurements w.r.t reference clock'
    )
    parser.add_argument('--log', help='Full path to LCM log', type=str)
    parser.add_argument('-d', '--default', help='Default options', action='store_true')
    args = parser.parse_args()
    plot_wrt_ref(args.log, args.default)


if __name__ == '__main__':
    main()
