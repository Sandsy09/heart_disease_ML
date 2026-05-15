"""
modelling/deal_variable_plots.py

Graphical output for DealVariableLogOddsAnalysis results.

Produces two types of output:

    Per-variable figure (4 panels):
        1. Log-odds per bin — overall population
        2. Log-odds per bin by Equifax band — shows shape divergence
        3. WoE per bin by Equifax band — complements the log-odds view
        4. Transformation comparison — original vs transformed log-odds

    Summary comparison figure (3 panels):
        1. Gini: base model vs interaction model per deal variable
        2. AIC delta — improvement from adding interaction term
        3. LR test p-values — statistical significance of each interaction

Why these charts:
    The log-odds shape chart directly answers whether a transformation is
    needed before WoE binning. If the relationship is curved or non-monotonic,
    the WoE bins are working harder than they should.

    Stratifying by Equifax band shows whether the *shape* changes across
    credit quality or only the level shifts. Shape change = genuine interaction;
    level shift = multiplicative structure approximately holds. This is the
    visual companion to the Breslow-Day test result.

    The WoE-by-band chart adds a second lens: if WoE values for the same
    bin diverge across bands, the bin is encoding different risk in different
    credit tiers. The transformation comparison closes the loop — it shows
    whether the suggested transform actually linearises the relationship.

    The summary comparison figure provides governance-ready evidence for
    why interaction terms were included in the model.

Usage
-----
    from modelling.deal_variable_plots import DealVariablePlotter

    plotter = DealVariablePlotter(save_dir="outputs/plots")

    # After running DealVariableLogOddsAnalysis.run():
    plotter.plot_all_variables(results, df_raw=dev_df, deal_vars=["ltv_ratio"])

    # After running compare_interaction_models():
    plotter.plot_model_comparison(comparison_df)

    # Or via the pipeline:
    pipeline.log_odds_analysis(...)          # generates results internally
    # then retrieve from the returned dict and pass here
"""

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

try:
    from .deal_variable_analysis import LogOddsResult
except ImportError:  # pragma: no cover - supports direct script-style imports
    from deal_variable_analysis import LogOddsResult

# Use non-interactive backend when running without a display
matplotlib.rcParams.update({
    "figure.dpi":        120,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "axes.grid.axis":    "y",
    "grid.alpha":        0.35,
    "grid.linestyle":    "--",
    "font.size":         9,
    "axes.titlesize":    10,
    "axes.labelsize":    9,
    "legend.fontsize":   8,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
})

# Colour palette — one colour per Equifax band, consistent across all charts
_BAND_COLOURS = ["#c0392b", "#e67e22", "#2980b9", "#27ae60"]
_BASE_COLOUR   = "#34495e"
_SPARSE_COLOUR = "#e74c3c"
_GOOD_COLOUR   = "#27ae60"


class DealVariablePlotter:
    """
    Produces matplotlib figures from DealVariableLogOddsAnalysis results.

    Parameters
    ----------
    save_dir : directory to save figures (PNG). If None, figures are shown
               interactively (requires a display / notebook environment).
    figsize_per_var : (width, height) for the 4-panel per-variable figure.
    figsize_summary : (width, height) for the summary comparison figure.
    """

    def __init__(
        self,
        save_dir:        Optional[str] = None,
        figsize_per_var: Tuple[float, float] = (16, 12),
        figsize_summary: Tuple[float, float] = (14, 5),
    ) -> None:
        self.save_dir        = Path(save_dir) if save_dir else None
        self.figsize_per_var = figsize_per_var
        self.figsize_summary = figsize_summary

        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plot_all_variables(
        self,
        results:    Dict[str, "LogOddsResult"],   # noqa: F821
        df_raw:     Optional[pd.DataFrame] = None,
        deal_vars:  Optional[List[str]]    = None,
    ) -> List[plt.Figure]:
        """
        Generate one 4-panel figure per deal variable.

        Parameters
        ----------
        results   : output of DealVariableLogOddsAnalysis.run()
        df_raw    : raw (pre-WoE) dataframe; required for transformation
                    comparison panel. If None, that panel is skipped.
        deal_vars : subset of variables to plot. Defaults to all in results.

        Returns
        -------
        List of matplotlib Figure objects (one per variable).
        """
        vars_to_plot = deal_vars or list(results.keys())
        figs = []
        for var in vars_to_plot:
            if var not in results:
                warnings.warn(f"No result found for '{var}' — skipping.")
                continue
            fig = self._plot_variable(var, results[var], df_raw)
            figs.append(fig)
        return figs

    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
    ) -> plt.Figure:
        """
        3-panel summary chart comparing base vs interaction model per
        deal variable.

        Expected columns from compare_interaction_models():
            variable, gini_base, gini_interaction, gini_uplift,
            delta_aic, lr_p_value, interaction_significant
        """
        fig = self._build_model_comparison_figure(comparison_df)
        self._save_or_show(fig, "model_comparison_summary")
        return fig

    # ------------------------------------------------------------------
    # Per-variable 4-panel figure
    # ------------------------------------------------------------------

    def _plot_variable(
        self,
        var:    str,
        result: "LogOddsResult",                  # noqa: F821
        df_raw: Optional[pd.DataFrame],
    ) -> plt.Figure:

        fig = plt.figure(figsize=self.figsize_per_var, constrained_layout=True)
        fig.suptitle(
            f"Deal Variable Analysis: {var.replace('_', ' ').title()}",
            fontsize=13, fontweight="bold", y=1.01,
        )

        gs = GridSpec(2, 2, figure=fig)

        ax_lo    = fig.add_subplot(gs[0, 0])   # Panel 1: overall log-odds
        ax_band  = fig.add_subplot(gs[0, 1])   # Panel 2: log-odds by band
        ax_woe   = fig.add_subplot(gs[1, 0])   # Panel 3: WoE by band
        ax_trans = fig.add_subplot(gs[1, 1])   # Panel 4: transformation

        self._panel_log_odds_overall(ax_lo, result)
        self._panel_log_odds_by_band(ax_band, result)
        self._panel_woe_by_band(ax_woe, result)
        self._panel_transformation(ax_trans, var, result, df_raw)

        self._save_or_show(fig, f"logodds_{var}")
        return fig

    # ------------------------------------------------------------------
    # Panel 1: Overall log-odds per bin
    # ------------------------------------------------------------------

    def _panel_log_odds_overall(
        self,
        ax:     plt.Axes,
        result: "LogOddsResult",                  # noqa: F821
    ) -> None:
        df = result.overall_log_odds.copy()
        if df.empty:
            ax.set_title("Overall Log-Odds (no data)")
            return

        x_labels = [str(b) for b in df["bin"]]
        x_pos    = np.arange(len(x_labels))

        # Bar: bad rate (secondary context), line: log-odds (primary)
        ax2 = ax.twinx()
        ax2.bar(
            x_pos, df["bad_rate"],
            color="#bdc3c7", alpha=0.45, label="Bad Rate",
            zorder=1,
        )
        ax2.set_ylabel("Bad Rate", color="#7f8c8d")
        ax2.tick_params(axis="y", labelcolor="#7f8c8d")
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)

        # Colour log-odds markers by sparse flag
        colours = [
            _SPARSE_COLOUR if s else _BASE_COLOUR
            for s in df["sparse"]
        ]
        ax.plot(
            x_pos, df["log_odds"],
            color=_BASE_COLOUR, linewidth=2, zorder=3, label="Log-Odds",
        )
        ax.scatter(x_pos, df["log_odds"], c=colours, s=55, zorder=4)

        # Annotate sparse bins
        for i, (lo, sp) in enumerate(zip(df["log_odds"], df["sparse"])):
            if sp:
                ax.annotate(
                    "sparse", (x_pos[i], lo),
                    textcoords="offset points", xytext=(0, 8),
                    fontsize=6.5, color=_SPARSE_COLOUR, ha="center",
                )

        ax.axhline(0, color="#95a5a6", linewidth=0.8, linestyle=":")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=40, ha="right", fontsize=7)
        ax.set_xlabel("Bin")
        ax.set_ylabel("Log-Odds")
        ax.set_title(
            f"Overall Log-Odds per Bin\n"
            f"Shape: {result.linearity_flag}  |  "
            f"Spearman ρ = {result.spearman_overall:.3f}"
            if not np.isnan(result.spearman_overall) else
            f"Overall Log-Odds per Bin\nShape: {result.linearity_flag}"
        )
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=7)

    # ------------------------------------------------------------------
    # Panel 2: Log-odds by Equifax band
    # ------------------------------------------------------------------

    def _panel_log_odds_by_band(
        self,
        ax:     plt.Axes,
        result: "LogOddsResult",                  # noqa: F821
    ) -> None:
        df = result.band_log_odds
        if df.empty:
            ax.set_title("Log-Odds by Equifax Band (no data)")
            return

        bands    = df["equifax_band"].unique().tolist()
        colours  = _band_colours(len(bands))

        # All bins in order (from overall)
        bin_order = result.overall_log_odds["bin"].tolist()
        x_labels  = [str(b) for b in bin_order]
        x_pos     = np.arange(len(x_labels))

        for band, colour in zip(bands, colours):
            band_df = df[df["equifax_band"] == band].copy()
            # Align to the common bin order
            band_df = band_df.set_index("bin").reindex(bin_order)
            lo_vals = band_df["log_odds"].values

            ax.plot(
                x_pos, lo_vals,
                color=colour, linewidth=1.8,
                marker="o", markersize=4,
                label=str(band),
            )

        ax.axhline(0, color="#95a5a6", linewidth=0.8, linestyle=":")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=40, ha="right", fontsize=7)
        ax.set_xlabel("Bin")
        ax.set_ylabel("Log-Odds")
        ax.set_title(
            "Log-Odds per Bin by Equifax Band\n"
            "Parallel lines → level shift only; diverging → genuine interaction"
        )
        ax.legend(title="Equifax Band", loc="best")

        # Shade the per-bin log-odds range to make divergence visible
        lo_wide = df.pivot_table(
            index="bin", columns="equifax_band", values="log_odds"
        ).reindex(bin_order)
        if not lo_wide.empty:
            lo_min = lo_wide.min(axis=1).values
            lo_max = lo_wide.max(axis=1).values
            ax.fill_between(
                x_pos, lo_min, lo_max,
                alpha=0.10, color="#7f8c8d", label="Band range",
            )

    # ------------------------------------------------------------------
    # Panel 3: WoE by Equifax band
    # ------------------------------------------------------------------

    def _panel_woe_by_band(
        self,
        ax:     plt.Axes,
        result: "LogOddsResult",                  # noqa: F821
    ) -> None:
        df = result.band_woe
        if df.empty:
            ax.set_title("WoE by Equifax Band (no data)")
            return

        bands    = df["equifax_band"].unique().tolist()
        colours  = _band_colours(len(bands))
        bin_order = result.overall_log_odds["bin"].tolist()
        x_labels  = [str(b) for b in bin_order]
        x_pos     = np.arange(len(x_labels))

        for band, colour in zip(bands, colours):
            band_df = (
                df[df["equifax_band"] == band]
                .set_index("bin")
                .reindex(bin_order)
            )
            ax.plot(
                x_pos, band_df["woe"].values,
                color=colour, linewidth=1.8,
                marker="s", markersize=4,
                label=str(band),
            )

        ax.axhline(0, color="#95a5a6", linewidth=0.8, linestyle=":")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=40, ha="right", fontsize=7)
        ax.set_xlabel("Bin")
        ax.set_ylabel("WoE")
        ax.set_title(
            "WoE per Bin by Equifax Band\n"
            "Consistent WoE → stable risk signal; diverging → band-specific effect"
        )
        ax.legend(title="Equifax Band", loc="best")

    # ------------------------------------------------------------------
    # Panel 4: Transformation comparison
    # ------------------------------------------------------------------

    def _panel_transformation(
        self,
        ax:     plt.Axes,
        var:    str,
        result: "LogOddsResult",                  # noqa: F821
        df_raw: Optional[pd.DataFrame],
    ) -> None:
        """
        Plot original log-odds alongside post-transformation log-odds.

        If transform_type is "none" or "na", shows a clean message instead
        of a redundant duplicate. If df_raw is not provided, shows a
        placeholder asking the caller to pass the raw dataframe.
        """
        transform_type = getattr(result, "transform_type", "none")

        if transform_type in ("none", "na"):
            ax.set_axis_off()
            msg = (
                "No transformation required.\n"
                "Log-odds relationship is sufficiently linear\n"
                "for WoE binning to capture it well."
                if transform_type == "none" else
                "Transformation not applicable\n(categorical variable)."
            )
            ax.text(
                0.5, 0.5, msg,
                transform=ax.transAxes,
                ha="center", va="center",
                fontsize=9, color="#7f8c8d",
                style="italic",
                bbox=dict(boxstyle="round,pad=0.6", fc="#ecf0f1", ec="#bdc3c7"),
            )
            ax.set_title("Transformation Comparison")
            return

        if df_raw is None or var not in df_raw.columns:
            ax.set_axis_off()
            ax.text(
                0.5, 0.5,
                f"Pass df_raw= to plot_all_variables()\nto see the {transform_type} "
                "transformation comparison.",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=8.5, color="#7f8c8d", style="italic",
                bbox=dict(boxstyle="round,pad=0.6", fc="#ecf0f1", ec="#bdc3c7"),
            )
            ax.set_title("Transformation Comparison")
            return

        target_col = _find_target_col(df_raw, result)
        if target_col is None:
            ax.set_axis_off()
            ax.set_title("Transformation Comparison (target column not found)")
            return

        # Compute transformed log-odds
        raw_vals = df_raw[var].dropna()
        try:
            trans_vals, trans_label = _apply_transform(
                df_raw[var].values, transform_type
            )
        except Exception as e:
            ax.set_axis_off()
            ax.set_title(f"Transformation failed: {e}")
            return

        df_trans = df_raw[[var, target_col]].copy()
        df_trans["_trans"] = trans_vals

        try:
            df_trans["_trans_bin"] = pd.qcut(
                df_trans["_trans"], q=10, duplicates="drop"
            )
        except Exception:
            df_trans["_trans_bin"] = pd.cut(
                df_trans["_trans"], bins=5
            )

        lo_trans = _compute_simple_log_odds(df_trans, "_trans_bin", target_col)

        # Original log-odds (from result)
        orig = result.overall_log_odds.copy()
        orig_x = np.linspace(0, 1, len(orig))
        trans_x = np.linspace(0, 1, len(lo_trans))

        ax.plot(
            orig_x, orig["log_odds"].values,
            color=_BASE_COLOUR, linewidth=2,
            marker="o", markersize=4,
            label="Original",
        )
        ax.plot(
            trans_x, lo_trans["log_odds"].values,
            color=_GOOD_COLOUR, linewidth=2,
            marker="s", markersize=4, linestyle="--",
            label=f"After {trans_label}",
        )

        ax.axhline(0, color="#95a5a6", linewidth=0.8, linestyle=":")
        ax.set_xlabel("Normalised bin position (0 = lowest, 1 = highest)")
        ax.set_ylabel("Log-Odds")
        ax.set_title(
            f"Transformation Comparison: Original vs {trans_label}\n"
            f"Suggested: {transform_type.upper()}  |  "
            f"A smoother, more linear curve confirms the transformation helps."
        )
        ax.legend(loc="best")

    # ------------------------------------------------------------------
    # Summary comparison figure
    # ------------------------------------------------------------------

    def _build_model_comparison_figure(
        self,
        df: pd.DataFrame,
    ) -> plt.Figure:
        """
        3-panel figure: Gini comparison, AIC delta, LR p-values.
        """
        required = {"variable", "gini_base", "gini_interaction",
                    "delta_aic", "lr_p_value", "interaction_significant"}
        missing  = required - set(df.columns)
        if missing:
            raise ValueError(
                f"comparison_df is missing columns: {missing}. "
                "Pass the output of compare_interaction_models()."
            )

        variables = df["variable"].tolist()
        x_pos     = np.arange(len(variables))
        bar_w     = 0.35

        fig, axes = plt.subplots(1, 3, figsize=self.figsize_summary,
                                 constrained_layout=True)
        fig.suptitle(
            "With vs Without Interaction — Model Comparison per Deal Variable",
            fontsize=11, fontweight="bold",
        )

        # --- Panel 1: Gini ---
        ax = axes[0]
        ax.bar(x_pos - bar_w / 2, df["gini_base"],
               width=bar_w, label="Base (no interaction)",
               color="#7f8c8d", alpha=0.85)
        ax.bar(x_pos + bar_w / 2, df["gini_interaction"],
               width=bar_w, label="With interaction",
               color="#2980b9", alpha=0.85)

        for i, (gb, gi) in enumerate(
            zip(df["gini_base"], df["gini_interaction"])
        ):
            uplift = gi - gb
            colour = _GOOD_COLOUR if uplift >= 0 else _SPARSE_COLOUR
            ax.annotate(
                f"{uplift:+.3f}",
                (x_pos[i] + bar_w / 2, gi),
                textcoords="offset points", xytext=(0, 4),
                ha="center", fontsize=7, color=colour, fontweight="bold",
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(variables, rotation=30, ha="right")
        ax.set_ylabel("Gini Coefficient")
        ax.set_title("Gini: Base vs Interaction\n(annotation = Gini uplift)")
        ax.legend(fontsize=7)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

        # --- Panel 2: ΔAIC ---
        ax = axes[1]
        colours_aic = [
            _GOOD_COLOUR if v < 0 else _SPARSE_COLOUR
            for v in df["delta_aic"]
        ]
        bars = ax.bar(x_pos, df["delta_aic"], color=colours_aic, alpha=0.85)
        ax.axhline(0, color="#2c3e50", linewidth=1.0)
        ax.axhline(-2, color="#27ae60", linewidth=0.8,
                   linestyle="--", label="Δ AIC = -2 threshold")

        for bar, val in zip(bars, df["delta_aic"]):
            ypos = val - 0.5 if val < 0 else val + 0.5
            ax.text(
                bar.get_x() + bar.get_width() / 2, ypos,
                f"{val:+.1f}", ha="center", va="top" if val < 0 else "bottom",
                fontsize=7, fontweight="bold",
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(variables, rotation=30, ha="right")
        ax.set_ylabel("Δ AIC  (interaction − base)")
        ax.set_title("AIC Change from Adding Interaction\n(green = improvement)")
        ax.legend(fontsize=7)

        # --- Panel 3: LR p-values ---
        ax = axes[2]
        colours_lr = [
            _GOOD_COLOUR if sig else "#95a5a6"
            for sig in df["interaction_significant"]
        ]
        ax.bar(x_pos, df["lr_p_value"], color=colours_lr, alpha=0.85)
        ax.axhline(0.05, color=_SPARSE_COLOUR, linewidth=1.2,
                   linestyle="--", label="p = 0.05")

        for i, p in enumerate(df["lr_p_value"]):
            ax.text(
                x_pos[i], p + 0.005, f"{p:.3f}",
                ha="center", va="bottom", fontsize=7,
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(variables, rotation=30, ha="right")
        ax.set_ylabel("LR Test p-value  (1 df)")
        ax.set_title(
            "Likelihood Ratio Test p-value\n"
            "(green = significant at 5%;  lower = stronger evidence)"
        )
        ax.legend(fontsize=7)

        return fig

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _save_or_show(self, fig: plt.Figure, name: str) -> None:
        if self.save_dir:
            path = self.save_dir / f"{name}.png"
            fig.savefig(path, bbox_inches="tight", dpi=150)
            print(f"  Saved: {path}")
            plt.close(fig)
        else:
            plt.show()


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _band_colours(n: int) -> List[str]:
    """Return n colours from the band palette, cycling if needed."""
    palette = _BAND_COLOURS + [
        "#8e44ad", "#16a085", "#d35400", "#2c3e50",
    ]
    return [palette[i % len(palette)] for i in range(n)]


def _apply_transform(
    values: np.ndarray,
    transform_type: str,
) -> Tuple[np.ndarray, str]:
    """
    Apply the named transformation to a numpy array.

    Returns (transformed_values, human_readable_label).
    Handles negative and zero values safely.
    """
    if transform_type == "log":
        shift = max(0, -values.min()) + 1e-6
        return np.log(values + shift), f"log(x + {shift:.3g})"
    elif transform_type == "sqrt":
        shift = max(0, -values.min())
        return np.sqrt(values + shift), f"sqrt(x + {shift:.3g})" if shift > 0 else "sqrt(x)"
    elif transform_type == "split":
        # For split, create a "distance from median" feature as a proxy
        med = float(np.nanmedian(values))
        return np.abs(values - med), f"|x − median| (split at {med:.2f})"
    else:
        return values, "none"


def _compute_simple_log_odds(
    df:         pd.DataFrame,
    bin_col:    str,
    target_col: str,
) -> pd.DataFrame:
    """Compute empirical log-odds per bin for a binned series."""
    rows = []
    for bin_val, grp in df.groupby(bin_col, observed=True):
        n_total = len(grp)
        n_bads  = int(grp[target_col].sum())
        n_goods = n_total - n_bads
        n_bads_adj  = max(n_bads,  0.5)
        n_goods_adj = max(n_goods, 0.5)
        rows.append({
            "bin":      bin_val,
            "n_total":  n_total,
            "n_bads":   n_bads,
            "log_odds": float(np.log(n_bads_adj / n_goods_adj)),
        })
    return pd.DataFrame(rows)


def _find_target_col(
    df_raw: pd.DataFrame,
    result: "LogOddsResult",                       # noqa: F821
) -> Optional[str]:
    """
    Try to locate the binary target column in df_raw.
    Checks common names; falls back to the first binary int column.
    """
    candidates = ["default_flag", "default", "bad", "target", "outcome"]
    for c in candidates:
        if c in df_raw.columns:
            return c
    # Fallback: first column with only 0/1 values
    for col in df_raw.columns:
        if df_raw[col].dropna().isin([0, 1]).all():
            return col
    return None
