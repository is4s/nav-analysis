from enum import IntEnum

import aspn23_lcm
import numpy as np
from aspn23 import AspnBase
from navanalysis.lcm.data import Data
from numpy.typing import NDArray


class ClockTimeFrame(IntEnum):
    AspnSystemTime = 0
    TAI = 1
    UTC = 2
    GPSSystemTime = 3
    GALSystemTime = 4
    GLOSystemTime = 5
    BEISystemTime = 6
    RESERVED_7 = 7
    RESERVED_8 = 8
    RESERVED_9 = 9
    RESERVED_10 = 10
    RESERVED_11 = 11
    RESERVED_12 = 12
    RESERVED_13 = 13
    RESERVED_14 = 14
    RESERVED_15 = 15
    RESERVED_16 = 16
    RESERVED_17 = 17
    RESERVED_18 = 18
    RESERVED_19 = 19
    RESERVED_20 = 20
    RESERVED_21 = 21
    RESERVED_22 = 22
    RESERVED_23 = 23
    RESERVED_24 = 24
    RESERVED_25 = 25
    RESERVED_26 = 26
    RESERVED_27 = 27
    RESERVED_28 = 28
    RESERVED_29 = 29
    RESERVED_30 = 30
    RESERVED_31 = 31
    RESERVED_32 = 32
    RESERVED_33 = 33
    RESERVED_34 = 34
    RESERVED_35 = 35
    RESERVED_36 = 36
    RESERVED_37 = 37
    RESERVED_38 = 38
    RESERVED_39 = 39
    RESERVED_40 = 40
    RESERVED_41 = 41
    RESERVED_42 = 42
    RESERVED_43 = 43
    RESERVED_44 = 44
    RESERVED_45 = 45
    RESERVED_46 = 46
    RESERVED_47 = 47
    RESERVED_48 = 48
    RESERVED_49 = 49
    RESERVED_50 = 50


class TimeData(Data):
    """
    This class will store data for a specific channel.

    time_of_validity (NDArray): Time of validity in time message

    meas (NDArray): If channel has MeasurementTimeDifference, then this is the time_diff_nsec value.
                    If channel has MeasurementTime, then this is the elapsed_nsec value.
                    Always integer nanoseconds (int64).
    error_model_params (NDArray): typically used to store extra data associated with timing messages such as filter states and sigmas

    sigma (NDArray): Standard deviation of each measurement (square root of the reported variance).
    is_coordinated (bool): Boolean flag for whether timing source is coordinated (UTC, TAI etc) or not (OCXO, TCXO etc).

    ids (list): Clock IDs for timing message.
    """

    time_of_validity: NDArray | list
    meas: NDArray | list
    error_model_params: NDArray | list
    sigma: NDArray | list
    clock_id: ClockTimeFrame

    def __init__(self, label):
        """TimeData."""
        super().__init__(label)
        self.time_of_validity = []
        self.meas = []
        self.sigma = []
        self.error_model_params = []
        self.clock_id: ClockTimeFrame

    def add_data(self, time, aspn_msg: AspnBase):
        """Add data."""
        if isinstance(aspn_msg, aspn23_lcm.measurement_time):
            assert len(aspn_msg.clock_id) == 1, 'Number of time measurements is not 1'
            meas = aspn_msg.elapsed_nsec[0]
            variance = aspn_msg.covariance[0][0]
            clock_id = aspn_msg.clock_id[0]
        elif isinstance(aspn_msg, aspn23_lcm.measurement_time_difference):
            meas = aspn_msg.time_diff_nsec
            variance = aspn_msg.variance
            clock_id = aspn_msg.clock_id1
        else:
            raise TypeError(
                f'Unsupported timing message type: {type(aspn_msg).__name__}'
            )

        # add data
        self.time_of_validity.append(aspn_msg.time_of_validity.elapsed_nsec)
        self.meas.append(meas)
        self.sigma.append(np.nan if variance < 0 else np.sqrt(variance))
        self.error_model_params.append(
            aspn_msg.error_model_params if aspn_msg.num_error_model_params != 0 else []
        )
        self.clock_id = ClockTimeFrame(clock_id)

    def to_numpy(self):
        """Convert measurements to arrays."""
        self.time_of_validity = np.array(self.time_of_validity)
        self.meas = np.array(self.meas)
        self.sigma = np.array(self.sigma)
        self.error_model_params = np.array(self.error_model_params)

    def __len__(self):
        """Returns length of TOV."""
        return len(self.time_of_validity)

    def crop(self, lo: int, hi: int) -> 'TimeData':
        new = TimeData(self.label)
        new.meas = np.array(self.meas)[lo:hi]
        new.time_of_validity = np.array(self.time_of_validity)[lo:hi]
        new.clock_id = self.clock_id

        # number of original samples
        num_samples = len(self)
        if len(self.sigma) == num_samples:
            new.sigma = np.array(self.sigma)[lo:hi]
        else:
            new.sigma = self.sigma
        if len(self.error_model_params) == num_samples:
            new.error_model_params = np.array(self.error_model_params)[lo:hi]
        else:
            new.error_model_params = self.error_model_params

        return new


class TimeDifferenceData(TimeData):
    """TimeData for MeasurementTimeDifference channels. meas is clock_id minus clock_id2."""

    clock_id2: ClockTimeFrame

    def add_data(self, time, aspn_msg: AspnBase):
        """Add data, also recording the second differenced clock."""
        super().add_data(time, aspn_msg)
        assert isinstance(aspn_msg, aspn23_lcm.measurement_time_difference)
        self.clock_id2 = ClockTimeFrame(aspn_msg.clock_id2)
