import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#9a9a9a"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"

DIRECTION_COLORS = {"upwards": BLUE, "downwards": ORANGE}
MODEL_COLORS = {"previous_price_baseline": NEUTRAL, "baseline_empirical_quantiles": NEUTRAL,
                "linear_quantile": BLUE, "quantile_forest": AQUA, "gbm_quantile": ORANGE}
POLICY_COLORS = {"agent": BLUE, "fixed": ORANGE, "last": VIOLET, "oracle": NEUTRAL, "forecast": YELLOW}
PERIOD_COLORS = {"train": "#eaf2fc", "validation": "#fdeee6", "test": "#e5f7f2"}

chf_formatter = FuncFormatter(lambda v, _: f"{v:,.0f}")


def use_style():
    """Light, recessive axes and grid; titles left-aligned."""
    plt.rcParams.update({
        "figure.dpi": 110, "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    })
