#!/usr/bin/env python3
"""
Timing kit validation.

Each time channel is used for a specific purpose.
- /ref/for/     - used to supply the TOV to the /timestamped channels. This TOV is in the `elapsed_nsec` field of the MeasurementTime message on that channel.
                  This is stored in the `meas` field of the TimeData object for this channel
- /sensor/      - used to supply the TOD to the /timestamped channels. This TOD is in the `elapsed_nsec` field of the MeasurementTime Message on that channel.
                  This is stored in the `meas` field of the TimeData object for this channel. For coordinated clocks this is a common TOD in UTC, TAI or some other
                  reference time frame. For uncoordinated clocks, this is a monotonically increasing counter (1,2,3....).
- /timestamped/ - These channels combine the TOD from /sensor channel with the TOV supplied from the /ref/for channel to create a timestamped message of when that
                  pulse arrived.

Since each channel has a different purposed and the data on the `elapsed_nsec` field may mean something different depending on channel, the `debug_time_data_channel` handles
which debug plots are used for which channel.


Args :
    - log: logfile to use
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from navanalysis.lcm.log_readers import read_time
from navanalysis.timing.plots import Plot

plt.rcParams.update({'font.size': 18})


def plot_meas_debug(logfile: str) -> None:
    """
    Plot debug of measurements.

    Args:
        - logfile (str) - Logfile to use
        - use_all (bool) - Boolean flag to use all channels in log that are time channels. Defaults to False.
    """
    log_data = read_time(
        logfile, read_all=True, truth_channel='/timestamped/sensor/ublox_ZED_F9T/time'
    )

    timestamped_channels = []
    ref_for_channels = []
    tod_for_channels = []

    for channel in log_data.data:
        if 'tdac' in channel:
            continue

        elif '/timestamped' in channel:
            timestamped_channels.append(channel)

        elif '/ref/for' in channel:
            ref_for_channels.append(channel)

        elif '/sensor' in channel:
            tod_for_channels.append(channel)

        elif channel == '/solution/pntos/time':
            timestamped_channels.append(channel)

        else:
            print(f'Skipping {channel}')
            continue

    ref_for_plot = Plot(
        '/ref/for Channel Debug Plot',
        'Time',
        'TOV Meas Diff [ns]',
        dynamic_legend=True,
        share_y_label=True,
    )

    sensor_for_plot = Plot(
        '/sensor/ Channel Debug Plot',
        'Time',
        'TOD Meas Diff [s]',
        dynamic_legend=True,
        share_y_label=True,
    )

    for channel in ref_for_channels:
        # This channel carries the TOV information in the _meas_ field
        tov_meas = np.diff(log_data.data[channel].meas)
        ref_for_plot.add_data(channel, np.arange(len(tov_meas)), tov_meas)

    for channel in tod_for_channels:
        # This channel carries the TOD information in the _meas_ field
        tod_meas = np.diff(log_data.data[channel].meas) / 1e9
        sensor_for_plot.add_data(channel, np.arange(len(tod_meas)), tod_meas)

    for channel in timestamped_channels:
        # This channel is combined ref + sensor channel information in TOV and meas field respectively
        tov = np.diff(log_data.data[channel].time_of_validity)
        tod = np.diff(log_data.data[channel].meas) / 1e9
        timestamped_plot = Plot(
            f'{channel} Debug',
            'Time',
            ['TOV Meas Diff [ns]', 'TOD Meas Diff [s]'],
            dynamic_legend=True,
        )
        timestamped_plot.add_data(channel, np.arange(len(tov)), [tov])
        timestamped_plot.add_data(channel, np.arange(len(tod)), [tod])
        timestamped_plot.plot()

    ref_for_plot.plot()
    sensor_for_plot.plot()

    plt.show()


def main():
    """Main."""
    parser = argparse.ArgumentParser(description='Plot timing kit validation')
    parser.add_argument('--log', help='Full path to LCM logfile', type=str)
    args = parser.parse_args()
    plot_meas_debug(args.log)


if __name__ == '__main__':
    main()
