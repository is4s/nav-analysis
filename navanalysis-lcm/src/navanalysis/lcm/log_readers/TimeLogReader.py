import aspn23_lcm
from navanalysis.lcm.data import FilterData, TimeData, TimeDifferenceData
from navanalysis.lcm.measurements import is_type

from .LogReader import LogReader


class TimeLogReader(LogReader[TimeData | FilterData]):
    filter_channel: str | None
    state_labels: list[str] | None

    def __init__(
        self,
        logfile: str,
        desired_types: tuple,
        save_all: bool,
        truth_channel: str | None = None,
        filter_channel: str | None = None,
        state_labels: list[str] | None = None,
    ):
        """
        Read timing channels.

        If filter_channel is given, that channel is always kept and stored as TimeData
        like any other channel. Its error_model_params are also unpacked into a
        FilterData stored under filter_channel + '/filter_data'.
        """
        super().__init__(
            logfile,
            TimeData,
            desired_types,
            save_all,
        )
        self.log_data.truth_channel = truth_channel
        self.filter_channel = filter_channel
        self.state_labels = state_labels

    def select_truth_channel(self) -> None:
        """Return the configured truth channel or select one interactively."""
        # FilterData has no clock measurement, so it can't be truth.
        channels = [
            channel
            for channel, data in self.log_data.data.items()
            if isinstance(data, TimeData)
        ]
        if not channels:
            raise ValueError('Cannot select a truth channel from an empty log')

        for index, channel in enumerate(channels):
            print(f'{channel}: {index}')

        selection = input('Please choose which channel to use as truth: ')
        try:
            channel_index = int(selection)
        except ValueError as error:
            raise ValueError(
                f'Invalid truth channel selection {selection!r}. Choose a channel number'
            ) from error

        if channel_index < 0 or channel_index >= len(channels):
            raise ValueError(
                f'Invalid truth channel selection {selection!r}. '
                f'Choose a number from 0 to {len(channels) - 1}'
            )

        self.log_data.truth_channel = channels[channel_index]

    @property
    def filter_data_key(self) -> str | None:
        """Key in log_data.data where the filter channel's FilterData is stored."""
        if self.filter_channel is None:
            return None
        return self.filter_channel + '/filter_data'

    def keep_msg(self, msg) -> bool:
        """
        Keep msg; channels carrying time differences are stored as TimeDifferenceData.

        The filter channel is always kept, and also gets a FilterData entry under
        filter_data_key.
        """
        is_new = msg.channel not in self.log_data.data
        if is_new and msg.channel == self.filter_channel:
            if not is_type(msg, *self.desired_types):
                self.channels_to_ignore.add(msg.channel)
                return False
            # Always keep the filter channel, even when prompting for the others.
            self.log_data.data[msg.channel] = self.new_data(msg.channel)
            assert self.filter_data_key is not None
            self.log_data.data[self.filter_data_key] = FilterData(
                self.filter_data_key, self.state_labels
            )
            keep = True
        else:
            keep = super().keep_msg(msg)

        # Swap the class before any data is added; assumes a channel carries one message type.
        if keep and is_new and is_type(msg, aspn23_lcm.measurement_time_difference):
            self.log_data.data[msg.channel] = TimeDifferenceData(msg.channel)
        return keep

    def save_msg(self, channel, time, aspn_msg):
        """Save msg as TimeData; the filter channel is also unpacked into FilterData."""
        super().save_msg(channel, time, aspn_msg)
        if channel == self.filter_channel:
            assert self.filter_data_key is not None
            self.log_data.data[self.filter_data_key].add_data(time, aspn_msg)

    def postprocess(self):
        if (
            self.filter_channel is not None
            and self.filter_channel not in self.log_data.data
        ):
            print(
                f'Filter channel {self.filter_channel!r} has no timing messages in the log'
            )

        if self.log_data.truth_channel is None:
            self.select_truth_channel()
        for channel_data in self.log_data.data.values():
            channel_data.to_numpy()
