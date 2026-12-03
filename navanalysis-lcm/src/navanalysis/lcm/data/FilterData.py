import numpy as np
from aspn23 import AspnBase
from numpy.typing import NDArray

from .Data import Data


class FilterData(Data):
    """
    Filter states and covariances carried in a timing channel's error_model_params.

    Each message's error_model_params interleaves the filter output as
    [state_0, cov_0, state_1, cov_1, ...].

    state_labels (list[str]): One label per state. Defaults to state_0..state_N-1,
                              with N taken from the first message.
    time (NDArray): Time of validity of each message, shape (num_samples,).
    states (NDArray): Filter states, shape (num_samples, num_states).
    covariance (NDArray): Covariance of each state, shape (num_samples, num_states).
    """

    state_labels: list[str] | None
    states: NDArray | list
    covariance: NDArray | list

    def __init__(self, label: str, state_labels: list[str] | None = None):
        super().__init__(label)
        self.state_labels = state_labels
        self.states = []
        self.covariance = []

    def add_data(self, time, aspn_msg: AspnBase):
        """Add the states and covariances from one timing message."""
        emp = np.asarray(aspn_msg.error_model_params, dtype=np.float64)
        if self.state_labels is None:
            self.state_labels = [f'state_{ii}' for ii in range(len(emp) // 2)]

        num_states = len(self.state_labels)
        if num_states == 0 or len(emp) != 2 * num_states:
            raise ValueError(
                f'{self.label}: expected {2 * num_states} error_model_params '
                f'(interleaved state/covariance for {num_states} states), got {len(emp)}'
            )

        self.time.append(aspn_msg.time_of_validity.elapsed_nsec)
        self.states.append(emp[::2])
        self.covariance.append(emp[1::2])

    def to_numpy(self):
        """Convert measurements to arrays."""
        self.time = np.array(self.time)
        self.states = np.array(self.states)
        self.covariance = np.array(self.covariance)

    def __len__(self):
        """Returns length of TOV."""
        return len(self.time)
