#!/usr/bin/env python3
"""
plot_timing_filter_states.

Plot each timing filter state and its covariance.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from navanalysis.lcm.data import LogData, TimeData
from navanalysis.lcm.log_readers import read_time
from navanalysis.timing.calculations import calc_interpolate
from navanalysis.timing.plots import Plot
from navanalysis.timing.utils import extract_filter_data

plt.rcParams.update({'font.size': 18})

REF_LABELS = ['Bias', 'Drift', 'Drift Rate']
UNITS = ['ns', 'ns/s', 'ns/s^2']


def plot_timing_filter(logfile: str, default: bool, num_ref_states: int):
    """Plots input clocks with respect to reference channel."""
    UBLOX = '/timestamped/sensor/ublox_ZED_F9T/time'

    TRUTH = None
    if default:
        TRUTH = UBLOX

    log_data: LogData = read_time(logfile, read_all=True, truth_channel=TRUTH)

    channel_to_plot = None
    if default:
        channel_to_plot = '/solution/pntos/time'
    else:
        for channel in log_data.data:
            choice = input(f'Found Channel {channel}. Plot? [y/n]: ')
            if choice.lower() == 'y':
                channel_to_plot = channel
                break

    states_data = extract_filter_data(log_data.data[channel_to_plot])  # ty: ignore[invalid-argument-type]
    num_states = len(states_data)

    # Get truth data for X-Axis
    truth_time_data: TimeData = log_data.data[log_data.truth_channel]
    for ii in range(num_states):
        # Get the name of the state data to plot
        if ii < num_ref_states:
            name = REF_LABELS[ii]
        else:
            name = input(f'Input name for state {ii}: ')

        print(f'Creating plot for {name}')
        plot = Plot(
            f'{name}',
            'Time [UTC]',
            'Filter State Value',
            legend=f'{name}',
            dynamic_legend=True,
            datetime_x_axis=True,
        )

        # interpolate state data to truth time so we can plot X axis in UTC
        clk_interp, truth_crop = calc_interpolate(states_data[ii], truth_time_data)

        plot.add_data(
            name,
            np.array(truth_crop.meas) / 1e9,
            clk_interp.meas,
            is_scatter=False,
        )
        plot.plot()

    plt.show()


def main():
    """Main."""
    parser = argparse.ArgumentParser(
        description='Plot input measurements w.r.t reference clock'
    )
    parser.add_argument('--log', help='Full path to LCM log', type=str)
    parser.add_argument(
        '--num-states',
        help='Number of states for reference clock. Typically 2 or 3. Defaults to 3.',
        type=int,
        default=3,
    )
    parser.add_argument('-d', '--default', help='Default options', action='store_true')
    args = parser.parse_args()
    plot_timing_filter(args.log, args.default, args.num_states)


if __name__ == '__main__':
    main()
