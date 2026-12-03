"""Utils for timing analysis."""

import time

import numpy as np
from navanalysis.lcm.data import ClockTimeFrame, LogData, TimeData


def extract_filter_data(
    filter_sol_channel: TimeData,
) -> list[TimeData]:
    states_and_covs = np.array(filter_sol_channel.error_model_params)
    states = states_and_covs[:, ::2]
    covs = states_and_covs[:, 1::2]

    all_state_data = []
    # For each state create a TimeData object
    for ii in range(states.shape[1]):
        state_data = TimeData(f'state_{ii}')
        state_data.clock_id = filter_sol_channel.clock_id
        state_data.time_of_validity = filter_sol_channel.time_of_validity
        # pass in the state measurement and covariance
        state_data.meas = states[:, ii].astype(np.float64)
        state_data.sigma = np.sqrt(covs[:, ii])
        all_state_data.append(state_data)

    return all_state_data


def is_coordinated(time_data: TimeData) -> bool:
    return ClockTimeFrame.TAI <= time_data.clock_id <= ClockTimeFrame.BEISystemTime
