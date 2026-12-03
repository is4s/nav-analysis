"""Plot."""

import os
from datetime import datetime, timezone
from typing import Callable, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from navanalysis.lcm.plots import PlotData
from numpy.typing import NDArray


class DynamicStatsLegend:
    """
    Updates legend with mean and std of visible data when zooming/panning.

    Example:
        fig, ax = plt.subplots()
        line, = ax.plot(x, y, label='Data')
        legend_updater = DynamicStatsLegend(ax)
        plt.show()
    """

    def __init__(
        self,
        ax: Axes,
        precision: int = 2,
        format_fn: Optional[Callable[[str, float, float], str]] = None,
    ):
        """
        Initialize the dynamic legend updater.

        Args:
            ax: Matplotlib axes to monitor
            precision: Number of decimal places for statistics
            format_fn: Optional custom formatter. Takes (label, mean, std) and
                      returns formatted string. Default shows "label (μ=X, σ=Y)"
        """
        self.ax = ax
        self.precision = precision
        self.format_fn = format_fn or self._default_format

        # Store original labels and line references
        self.lines = []
        self.original_labels = []

        # Get all lines that have labels
        for line in ax.get_lines():
            label: str = str(line.get_label())
            if label and not label.startswith('_'):
                self.lines.append(line)
                self.original_labels.append(label)

        # Connect to axis limit change events
        self.ax.callbacks.connect('xlim_changed', self._on_lims_change)
        self.ax.callbacks.connect('ylim_changed', self._on_lims_change)

        # Initial update
        self._update_legend()

    def _default_format(self, label: str, mean: float, std: float) -> str:
        """Default formatter for legend entries."""
        return f'{label} (μ={mean:.{self.precision}f}, σ={std:.{self.precision}f})'

    def _get_visible_data(self, line: Line2D) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract data points that are within current axis limits.

        Returns:
            Tuple of (x_visible, y_visible) arrays
        """
        xdata = np.asarray(line.get_xdata())
        ydata = np.asarray(line.get_ydata())

        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()

        # Convert datetime objects to matplotlib numeric format for comparison
        if len(xdata) > 0 and isinstance(xdata[0], datetime):
            xdata_numeric = mdates.date2num(xdata)
        else:
            xdata_numeric = xdata

        # Find indices where both x and y are within visible range
        x_mask = (xdata_numeric >= xlim[0]) & (xdata_numeric <= xlim[1])
        y_mask = (ydata >= ylim[0]) & (ydata <= ylim[1])
        visible_mask = x_mask & y_mask

        return xdata[visible_mask], ydata[visible_mask]

    def _compute_stats(self, data: np.ndarray) -> tuple[float, float]:
        """
        Compute mean and standard deviation, handling edge cases.

        Returns:
            Tuple of (mean, std)
        """
        if len(data) == 0:
            return np.nan, np.nan
        elif len(data) == 1:
            return data[0], 0.0
        else:
            return np.mean(data), np.std(data, ddof=1)

    def _update_legend(self):
        """Update legend with current statistics."""
        new_labels = []

        for line, original_label in zip(self.lines, self.original_labels):
            x_visible, y_visible = self._get_visible_data(line)

            if len(y_visible) > 0:
                mean, std = self._compute_stats(y_visible)
                new_label = self.format_fn(original_label, mean, std)
            else:
                new_label = f'{original_label} (no visible data)'

            new_labels.append(new_label)

        # Update legend
        if self.lines:
            self.ax.legend(self.lines, new_labels, loc=1)

    def _on_lims_change(self, ax):
        """Callback for axis limit changes."""
        self._update_legend()
        self.ax.figure.canvas.draw_idle()

    def set_format(self, format_fn: Callable[[str, float, float], str]):
        """
        Change the format function and update legend.

        Args:
            format_fn: Function taking (label, mean, std) returning formatted string
        """
        self.format_fn = format_fn
        self._update_legend()

    def reset_labels(self):
        """Reset legend to original labels without statistics."""
        if self.lines:
            self.ax.legend(self.lines, self.original_labels)


class Plot:
    """Plot class."""

    title: str
    legend: str | None
    xlabel: str
    ylabels: list[str]

    data: list[PlotData]

    # Plot parameters
    equal: bool

    def __init__(
        self,
        title,
        xlabel,
        ylabels,
        legend=None,
        equal=False,
        log_plot=False,
        dynamic_legend=False,
        share_y_label=False,
        datetime_x_axis=False,
        legend_precision: int = 2,
        legend_format_fn: Optional[Callable[[str, float, float], str]] = None,
    ):
        """__init__."""
        self.title = title
        self.xlabel = xlabel
        if isinstance(ylabels, str):
            self.ylabels = [ylabels]
        else:
            self.ylabels = ylabels
        self.legend = legend
        self.equal = equal
        self.log = log_plot
        self.dynamic_legend = dynamic_legend
        self.legend_precision = legend_precision
        self.legend_format_fn = legend_format_fn
        self.share_y_label: bool = share_y_label
        self.datetime_x_axis: bool = datetime_x_axis
        self.data = []
        self.legend_updaters: list[DynamicStatsLegend] = []

    def add_data(
        self,
        label: str,
        x: NDArray,
        y: list[NDArray] | NDArray,
        is_scatter=False,
        **kwargs,
    ):
        """add_data."""
        if isinstance(y, np.ndarray):
            if y.ndim == 1:
                y = [y]
            elif y.ndim == 2 and y.shape[1] != x.size:
                # Ensure y is N x M, where N=number of subplots and M=number of points
                y = y.T
        if self.datetime_x_axis:
            x = np.array(
                [datetime.fromtimestamp(int(secs), timezone.utc) for secs in x]
            )
        self.data.append(PlotData(label, x, y, is_scatter=is_scatter, **kwargs))

    def plot(self, save_dir: str | None = None):
        """Base plotting function."""
        # in the base case, calculate number of subplots based on
        # ylabels. In special case, length of the data
        if not self.share_y_label:
            num_subplots = len(self.ylabels)
        else:
            num_subplots = len(self.data)

        axes_list: list[Axes] = []

        if num_subplots == 1:
            # One plot
            fig, ax = plt.subplots()
            for data in self.data:
                data.plot(ax)
            ax.set_ylabel(self.ylabels[0])
            axes_list = [ax]
        else:
            axes: list[Axes]
            fig, axes = plt.subplots(
                num=self.title, nrows=num_subplots, ncols=1, sharex=True
            )
            if self.share_y_label:
                fig.supylabel(self.ylabels[0])
            # Plot data for one subplot at a time
            for y_idx in range(num_subplots):
                data = self.data[y_idx]
                data.plot(axes[y_idx], y_idx=0)
                if not self.share_y_label:
                    axes[y_idx].set_ylabel(self.ylabels[y_idx])
            axes_list = axes

        plt.suptitle(self.title)
        plt.xlabel(self.xlabel)
        if self.log:
            plt.xscale('log')
            plt.yscale('log')
            plt.grid(True, which='both')
        if self.equal:
            plt.axis('equal')
        if self.legend:
            plt.legend(self.legend, loc='upper right')
        else:
            plt.legend(loc='upper right')

        if self.datetime_x_axis:
            plt.gca().xaxis.set_major_locator(MaxNLocator(8))
            plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))

        # Create dynamic legend updaters if enabled
        if self.dynamic_legend:
            self.legend_updaters = []
            for ax in axes_list:
                updater = DynamicStatsLegend(
                    ax,
                    precision=self.legend_precision,
                    format_fn=self.legend_format_fn,
                )
                self.legend_updaters.append(updater)

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            filename = os.path.join(save_dir, self.title)
            plt.savefig(f'{filename}.png', dpi=300)

    def set_legend_format(self, format_fn: Callable[[str, float, float], str]):
        """
        Change the format function for dynamic legends.

        Args:
            format_fn: Function taking (label, mean, std) returning formatted string
        """
        for updater in self.legend_updaters:
            updater.set_format(format_fn)

    def reset_legend_labels(self):
        """Reset legends to original labels without statistics."""
        for updater in self.legend_updaters:
            updater.reset_labels()
