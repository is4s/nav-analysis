#!/usr/bin/env python3
"""
plot_timing_filter_error_plotly.

Plot timing filter error relative to truth as an interactive HTML file.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from navanalysis.lcm.data import LogData, TimeData
from navanalysis.lcm.log_readers import read_time
from navanalysis.timing.calculations import calc_interpolate, calc_wrt_truth


def plot_timing_filter_error(logfile: str, default: bool):
    """Plot timing filter error and one-sigma uncertainty relative to truth."""
    ublox = '/timestamped/sensor/ublox_ZED_F9T/time'

    truth_channel = ublox if default else None
    log_data: LogData = read_time(
        logfile,
        read_all=True,
        truth_channel=truth_channel,
    )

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

    figure = go.Figure()
    truth_time_data: TimeData = log_data.data[log_data.truth_channel]

    for channel, offset in zip(channels_to_plot, offsets):
        filter_interp, truth_crop = calc_interpolate(
            log_data.data[channel], truth_time_data
        )
        filter_error = calc_wrt_truth(truth_crop, filter_interp, offset, None)
        timestamps = [
            datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
            for timestamp in np.asarray(truth_crop.meas) / 1e9
        ]

        figure.add_trace(
            go.Scatter(
                x=timestamps,
                y=filter_error,
                mode='lines',
                name=channel,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=timestamps,
                y=np.asarray(filter_interp.sigma) * 1e9,
                mode='lines',
                name=f'+/- 1 Sigma',
                line={'color': 'red'},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=timestamps,
                y=-np.asarray(filter_interp.sigma) * 1e9,
                mode='lines',
                name=f'+/- 1 Sigma',
                line={'color': 'red'},
                showlegend=False,
            )
        )

    figure.update_layout(
        title='Timing Filter Error w.r.t. Truth',
        xaxis_title='Time [UTC]',
        yaxis_title='Timing Filter Error [ns]',
    )
    output_path = Path(logfile).parent / 'timing_filter_error.html'
    figure.write_html(output_path)
    print(f'Saved plot to {output_path}')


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
