from __future__ import annotations

import re
import textwrap
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.ticker import FormatStrFormatter
from plotly.subplots import make_subplots


MODEL_COLORS = {
    "Clinical": "#0072B2",
    "Clinical + RNA": "#D55E00",
    "Clinical + CNA": "#009E73",
    "Multi-Omics": "#CC79A7",
}
SCENARIO_COLORS = {
    "All modalities": "#4B5563",
    "RNA missing": "#009E73",
    "CNA missing": "#D55E00",
    "RNA and CNA missing": "#CC79A7",
}
PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "gray": "#6B7280",
    "grid": "#E5E7EB",
    "text": "#1F2937",
}
MODEL_ORDER = list(MODEL_COLORS)
MODEL_CODES = {
    "Clinical": "M1_Clinical",
    "Clinical + RNA": "M2_Clinical_RNA",
    "Clinical + CNA": "M3_Clinical_CNA",
    "Multi-Omics": "M4_Multimodal",
}
COEFFICIENT_FILES = {
    "Clinical": "Coefficients_Clinical.csv",
    "Clinical + RNA": "Coefficients_Clinical_RNA.csv",
    "Clinical + CNA": "Coefficients_Clinical_CNA.csv",
    "Multi-Omics": "Coefficients_Multi_Omics.csv",
}
CALIBRATION_FILES = [
    ("Clinical", "M1_Clinical_calibration.csv"),
    ("Clinical + RNA", "M2_Clinical_RNA_calibration.csv"),
    ("Clinical + CNA", "M3_Clinical_CNA_calibration.csv"),
    ("Multi-Omics", "M4_Multimodal_calibration.csv"),
]

PNG_DPI = 600
PUBLICATION_DIR = Path(__file__).parent / "publication_figures"


def style_publication_plot(fig, height=440):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", size=13, color=PALETTE["text"]),
        title=dict(font=dict(size=17, color=PALETTE["text"]), x=0.02, xanchor="left"),
        margin=dict(l=30, r=24, t=58, b=52),
        height=height,
        autosize=True,
        hoverlabel=dict(font=dict(family="Arial, sans-serif", size=12)),
    )
    fig.update_xaxes(
        gridcolor=PALETTE["grid"],
        zerolinecolor="#9CA3AF",
        linecolor="#9CA3AF",
        ticks="outside",
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=PALETTE["grid"],
        zerolinecolor="#9CA3AF",
        linecolor="#9CA3AF",
        ticks="outside",
        automargin=True,
    )
    return fig


def build_cohort_chart(cohort):
    data = cohort.set_index("Cohort").loc[["Training", "Testing"]].reset_index()
    fig = go.Figure()
    for column, label, color in (
        ("Events", "Events", PALETTE["orange"]),
        ("Censored", "Censored", PALETTE["blue"]),
    ):
        fig.add_trace(
            go.Bar(
                x=data[column],
                y=data["Cohort"],
                name=label,
                orientation="h",
                marker_color=color,
                text=data[column],
                textposition="inside",
                customdata=np.column_stack(
                    [data["Patients"], data["Events"], data["Censored"]]
                ),
                hovertemplate=(
                    "%{y}<br>%{fullData.name}: %{x:,}<br>"
                    "Patients: %{customdata[0]:,}<br>"
                    "Events: %{customdata[1]:,}<br>"
                    "Censored: %{customdata[2]:,}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title="Landmark cohort by split",
        barmode="stack",
        xaxis_title="Patients",
        yaxis_title=None,
        legend_title=None,
    )
    fig.update_xaxes(rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    return style_publication_plot(fig, height=320)


def build_performance_chart(performance):
    data = performance.set_index("Model").loc[MODEL_ORDER].reset_index()
    fig = go.Figure()
    for _, row in data.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[row["Test C-index"]],
                y=[row["Model"]],
                mode="markers",
                name=row["Model"],
                marker=dict(color=MODEL_COLORS[row["Model"]], size=12, line=dict(width=1, color="#FFFFFF")),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[row["CI upper"] - row["Test C-index"]],
                    arrayminus=[row["Test C-index"] - row["CI lower"]],
                    color=MODEL_COLORS[row["Model"]],
                    thickness=2,
                    width=6,
                ),
                customdata=[[row["CI lower"], row["CI upper"], row["Test patients"], row["Test events"]]],
                hovertemplate=(
                    "%{y}<br>Test C-index: %{x:.6f}<br>"
                    "95% CI: %{customdata[0]:.6f}–%{customdata[1]:.6f}<br>"
                    "Test patients: %{customdata[2]:,}<br>"
                    "Test events: %{customdata[3]:,}<extra></extra>"
                ),
                showlegend=False,
            )
        )
    fig.update_layout(
        title="Held-out test C-index with 95% confidence intervals",
        xaxis_title="Test C-index",
        yaxis_title=None,
        showlegend=False,
    )
    fig.update_xaxes(range=[0.38, 0.72], tickformat=".2f", dtick=0.05)
    fig.update_yaxes(categoryorder="array", categoryarray=MODEL_ORDER[::-1])
    return style_publication_plot(fig, height=370)


def build_cross_validation_chart(cv_results):
    data = cv_results.set_index("Model").loc[MODEL_ORDER].reset_index()
    fig = go.Figure()
    for _, row in data.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[row["CV mean"]],
                y=[row["Model"]],
                mode="markers",
                name=row["Model"],
                marker=dict(color=MODEL_COLORS[row["Model"]], size=11, line=dict(width=1, color="#FFFFFF")),
                error_x=dict(
                    type="data",
                    symmetric=True,
                    array=[row["CV SD"]],
                    color=MODEL_COLORS[row["Model"]],
                    thickness=2,
                    width=6,
                ),
                customdata=[[row["CV SD"]]],
                hovertemplate=(
                    "%{y}<br>CV mean: %{x:.6f}<br>"
                    "CV SD: %{customdata[0]:.6f}<extra></extra>"
                ),
                showlegend=False,
            )
        )
    fig.update_layout(
        title="Cross-validation C-index (mean ± SD)",
        xaxis_title="Cross-validation C-index",
        yaxis_title=None,
        showlegend=False,
    )
    fig.update_xaxes(range=[0.52, 0.74], tickformat=".2f", dtick=0.05)
    fig.update_yaxes(categoryorder="array", categoryarray=MODEL_ORDER[::-1])
    return style_publication_plot(fig, height=370)


def build_calibration_chart(curves):
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[model for model, _ in curves],
        horizontal_spacing=0.12,
        vertical_spacing=0.16,
    )
    for index, (model, curve) in enumerate(curves):
        row = index // 2 + 1
        column = index % 2 + 1
        data = curve.sort_values("predicted")
        fig.add_trace(
            go.Scatter(
                x=data["predicted"],
                y=data["observed_ipcw"],
                mode="lines+markers",
                name=model,
                marker=dict(size=9, color=MODEL_COLORS[model], line=dict(width=1, color="#FFFFFF")),
                line=dict(width=2.5, color=MODEL_COLORS[model]),
                customdata=data[["n"]],
                hovertemplate=(
                    f"{model}<br>Mean predicted survival: %{{x:.4f}}<br>"
                    "Observed survival (IPCW): %{y:.4f}<br>"
                    "Patients per bin: %{customdata[0]:.0f}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=row,
            col=column,
        )
        fig.add_trace(
            go.Scatter(
                x=[0.78, 0.95],
                y=[0.78, 0.95],
                mode="lines",
                line=dict(color=PALETTE["gray"], width=1.5, dash="dash"),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=row,
            col=column,
        )
        fig.update_xaxes(
            title_text="Mean predicted survival",
            range=[0.78, 0.95],
            tickvals=[0.80, 0.85, 0.90, 0.95],
            tickformat=".2f",
            row=row,
            col=column,
        )
        fig.update_yaxes(
            title_text="Observed survival (IPCW)",
            range=[0.78, 0.95],
            tickvals=[0.80, 0.85, 0.90, 0.95],
            tickformat=".2f",
            row=row,
            col=column,
        )
    fig.update_layout(
        title="48-month calibration by model",
        showlegend=False,
        margin=dict(l=76, r=24, t=76, b=66),
    )
    return style_publication_plot(fig, height=700)


def build_missing_modality_chart(results):
    scenario_order = [
        "All modalities",
        "RNA missing",
        "CNA missing",
        (
            "Both omics missing"
            if "Both omics missing" in set(results["Scenario"])
            else "RNA and CNA missing"
        ),
    ]
    data = results.set_index("Scenario").loc[scenario_order].reset_index()
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=["Test C-index", "Difference from all modalities"],
        horizontal_spacing=0.14,
        column_widths=[0.52, 0.48],
    )
    for _, row in data.iterrows():
        color = SCENARIO_COLORS.get(
            row["Scenario"], SCENARIO_COLORS["RNA and CNA missing"]
        )
        fig.add_trace(
            go.Scatter(
                x=[row["C-index"]],
                y=[row["Scenario"]],
                mode="markers+text",
                text=[f"{row['C-index']:.3f}"],
                textposition="top center",
                marker=dict(size=12, color=color, line=dict(width=1, color="#FFFFFF")),
                name=row["Scenario"],
                hovertemplate="%{y}<br>C-index: %{x:.6f}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=[row["Delta C-index"]],
                y=[row["Scenario"]],
                orientation="h",
                marker_color=color,
                text=[f"{row['Delta C-index']:+.3f}"],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}<br>Δ C-index: %{x:+.6f}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(
        title_text="Test C-index",
        range=[0.52, 0.62],
        tickformat=".2f",
        dtick=0.025,
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="Δ C-index",
        range=[-0.045, 0.045],
        tickformat="+.2f",
        dtick=0.02,
        zeroline=True,
        zerolinecolor=PALETTE["gray"],
        zerolinewidth=2,
        row=1,
        col=2,
    )
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=scenario_order[::-1],
        row=1,
        col=1,
    )
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=scenario_order[::-1],
        row=1,
        col=2,
    )
    fig.update_layout(
        title="Performance across missing-modality scenarios",
        showlegend=False,
        margin=dict(l=38, r=54, t=76, b=54),
    )
    return style_publication_plot(fig, height=440)


def build_at_risk_chart(number_at_risk):
    data = number_at_risk.sort_values("Months")
    fig = go.Figure(
        go.Scatter(
            x=data["Months"],
            y=data["Patients_at_risk"],
            mode="lines+markers",
            line=dict(color=PALETTE["blue"], width=3, shape="hv"),
            marker=dict(size=9, color=PALETTE["blue"], line=dict(width=1, color="#FFFFFF")),
            hovertemplate="%{x} months<br>Patients at risk: %{y:,}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        title="Patients at risk over follow-up",
        xaxis_title="Months after 60-month landmark",
        yaxis_title="Patients at risk",
        showlegend=False,
    )
    fig.update_xaxes(range=[0, 60], dtick=12, tickformat=".0f")
    fig.update_yaxes(rangemode="tozero", tickformat=",")
    return style_publication_plot(fig, height=370)


def format_feature_name(feature):
    label = re.sub(r"^(numeric|categorical)__", "", str(feature))
    direct_labels = {
        "AGE_AT_DIAGNOSIS": "Age at diagnosis",
        "ER_STATUS_Positive": "ER status: positive",
        "GRADE": "Grade",
        "INFERRED_MENOPAUSAL_STATE_Pre": "Menopause: pre",
        "LYMPH_NODES_EXAMINED_POSITIVE": "Positive lymph nodes",
        "PR_STATUS_Positive": "PR status: positive",
        "TUMOR_SIZE": "Tumor size",
        "TUMOR_STAGE": "Tumor stage",
    }
    if label in direct_labels:
        return direct_labels[label]
    if label.startswith("HISTOLOGICAL_SUBTYPE_"):
        label = f"Histology: {label[len('HISTOLOGICAL_SUBTYPE_'):]}"
    elif label.startswith("CNA_"):
        label = f"CNA {label[len('CNA_'):]}"
    elif label.startswith("RNA_"):
        label = f"RNA {label[len('RNA_'):]}"
    label = re.sub(r"\s*/\s*", "/", label.replace("_", " "))
    return textwrap.fill(label, width=32, break_long_words=False)


def build_coefficient_chart(coefficients, model):
    data = coefficients.sort_values("Absolute_Coefficient", ascending=False).head(15)
    data = data.sort_values("coef")
    labels = [format_feature_name(feature) for feature in data["Feature"]]
    colors = [
        PALETTE["orange"] if value >= 0 else PALETTE["blue"]
        for value in data["coef"]
    ]
    fig = go.Figure(
        go.Bar(
            x=data["coef"],
            y=labels,
            orientation="h",
            marker_color=colors,
            customdata=data[["Absolute_Coefficient"]],
            hovertemplate=(
                "%{y}<br>Cox coefficient: %{x:.4f}<br>"
                "Absolute magnitude: %{customdata[0]:.4f}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line_color=PALETTE["gray"], line_dash="dash", line_width=1.5)
    fig.update_layout(
        title=f"15 largest Cox coefficients by absolute magnitude — {model}",
        xaxis_title="Cox coefficient",
        yaxis_title=None,
        showlegend=False,
        margin=dict(l=42, r=24, t=70, b=52),
    )
    extent = max(abs(data["coef"].min()), abs(data["coef"].max()), 0.05) * 1.18
    fig.update_xaxes(range=[-extent, extent], tickformat=".2f")
    fig.update_yaxes(automargin=True)
    return style_publication_plot(fig, height=max(440, 30 * len(data) + 90))


def _read_csv(root, relative_path, required_columns):
    path = Path(root) / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Required figure source is missing: {relative_path}")
    frame = pd.read_csv(path)
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(
            f"{relative_path} is missing columns: {', '.join(missing)}"
        )
    if frame.empty:
        raise ValueError(f"Required figure source is empty: {relative_path}")
    return frame


def _validate_models(frame, column, source):
    codes = frame[column].astype(str)
    if len(frame) != len(MODEL_CODES) or not codes.is_unique or set(codes) != set(MODEL_CODES.values()):
        raise ValueError(f"{source} must contain one row for each of the four models")


def _configure_matplotlib():
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#9CA3AF",
            "axes.labelcolor": PALETTE["text"],
            "text.color": PALETTE["text"],
            "xtick.color": PALETTE["text"],
            "ytick.color": PALETTE["text"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _style_axis(axis, grid_axis="x"):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#9CA3AF")
    axis.spines["bottom"].set_color("#9CA3AF")
    axis.tick_params(length=3, color="#6B7280")
    axis.grid(axis=grid_axis, color=PALETTE["grid"], linewidth=0.7)
    axis.set_axisbelow(True)


def _save_figure(figure, output_dir, name, width, height):
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.set_size_inches(width, height)
    figure.tight_layout(pad=1.15)
    for extension in ("png", "pdf", "svg"):
        options = {"format": extension, "bbox_inches": "tight", "facecolor": "white"}
        if extension == "png":
            options["dpi"] = PNG_DPI
        if extension in {"pdf", "svg"}:
            options["metadata"] = {
                "Title": name.replace("_", " "),
                "Creator": "Breast Cancer Landmark RFS Research Dashboard",
            }
        output_path = output_dir / f"{name}.{extension}"
        figure.savefig(output_path, **options)
        if extension == "svg":
            svg_lines = output_path.read_text(encoding="utf-8").splitlines()
            output_path.write_text(
                "\n".join(line.rstrip() for line in svg_lines) + "\n",
                encoding="utf-8",
            )
    plt.close(figure)


def _model_data(root):
    performance = _read_csv(
        root,
        "results/Table_1_model_performance.csv",
        {"model", "cindex", "lower_95", "upper_95", "cv_mean", "cv_sd"},
    )
    _validate_models(performance, "model", "Table_1_model_performance.csv")
    performance["Model"] = performance["model"].map(
        {code: label for label, code in MODEL_CODES.items()}
    )
    performance = performance.set_index("Model").loc[MODEL_ORDER].reset_index()
    return performance


def _plot_cohort(root, output_dir):
    data = _read_csv(
        root,
        "results/01_endpoint_audit.csv",
        {"Cohort", "Patients", "Events", "Censored"},
    )
    data = data.set_index("Cohort").loc[["Training", "Testing"]].reset_index()
    figure, axis = plt.subplots(figsize=(3.5, 2.9))
    y = np.arange(len(data))
    axis.barh(y, data["Events"], color=PALETTE["orange"], label="Events")
    axis.barh(
        y,
        data["Censored"],
        left=data["Events"],
        color=PALETTE["blue"],
        label="Censored",
    )
    for index, row in data.iterrows():
        axis.text(
            row["Patients"] + 10,
            index,
            f"n = {row['Patients']:,}",
            va="center",
            fontsize=8,
        )
    axis.set_yticks(y, data["Cohort"])
    axis.invert_yaxis()
    axis.set_xlabel("Patients")
    axis.set_title("Landmark cohort by split", loc="left", pad=8)
    axis.set_xlim(0, data["Patients"].max() * 1.25)
    axis.legend(frameon=False, loc="lower right")
    _style_axis(axis)
    _save_figure(figure, output_dir, "cohort_split", 3.5, 2.9)


def _plot_performance(data, output_dir):
    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(len(data))
    for index, row in data.iterrows():
        axis.errorbar(
            row["cindex"],
            index,
            xerr=np.array(
                [[row["cindex"] - row["lower_95"]], [row["upper_95"] - row["cindex"]]]
            ),
            color=MODEL_COLORS[row["Model"]],
            marker="o",
            markersize=6,
            linewidth=1.7,
            capsize=4,
            zorder=3,
        )
    axis.set_yticks(y, data["Model"])
    axis.invert_yaxis()
    axis.set_xlim(0.38, 0.72)
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.set_xlabel("Test C-index")
    axis.set_title("Held-out test C-index with 95% confidence intervals", loc="left", pad=8)
    _style_axis(axis)
    _save_figure(figure, output_dir, "model_performance", 7.2, 3.8)


def _plot_cross_validation(data, output_dir):
    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(len(data))
    for index, row in data.iterrows():
        axis.errorbar(
            row["cv_mean"],
            index,
            xerr=row["cv_sd"],
            color=MODEL_COLORS[row["Model"]],
            marker="o",
            markersize=6,
            linewidth=1.7,
            capsize=4,
            zorder=3,
        )
    axis.set_yticks(y, data["Model"])
    axis.invert_yaxis()
    axis.set_xlim(0.52, 0.74)
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.set_xlabel("Cross-validation C-index (mean ± SD)")
    axis.set_title("Cross-validation comparison", loc="left", pad=8)
    _style_axis(axis)
    _save_figure(figure, output_dir, "cross_validation", 7.2, 3.8)


def _plot_calibration(root, output_dir):
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
    for axis, (model, file_name) in zip(axes.flat, CALIBRATION_FILES):
        curve = _read_csv(
            root,
            f"results/{file_name}",
            {"predicted", "observed_ipcw", "n"},
        ).sort_values("predicted")
        if (
            len(curve) != 5
            or not pd.to_numeric(curve["n"], errors="coerce").eq(41).all()
            or curve[["predicted", "observed_ipcw"]].isna().any().any()
        ):
            raise ValueError(f"{file_name} must contain five measured points with n=41")
        axis.plot(
            curve["predicted"],
            curve["observed_ipcw"],
            color=MODEL_COLORS[model],
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            label="Observed calibration",
        )
        axis.plot(
            [0.78, 0.95],
            [0.78, 0.95],
            color=PALETTE["gray"],
            linestyle="--",
            linewidth=1.2,
            label="Ideal calibration",
        )
        axis.set_title(model, loc="left", pad=6)
        axis.set_xlim(0.78, 0.95)
        axis.set_ylim(0.78, 0.95)
        axis.set_xticks([0.80, 0.85, 0.90, 0.95])
        axis.set_yticks([0.80, 0.85, 0.90, 0.95])
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        _style_axis(axis, grid_axis="both")
    axes[1, 0].set_xlabel("Mean predicted survival")
    axes[1, 1].set_xlabel("Mean predicted survival")
    axes[0, 0].set_ylabel("Observed survival (IPCW)")
    axes[1, 0].set_ylabel("Observed survival (IPCW)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("48-month calibration by model", x=0.06, ha="left", fontsize=11)
    _save_figure(figure, output_dir, "calibration_48_month", 7.2, 5.8)


def _plot_missing_modality(root, output_dir):
    data = _read_csv(
        root,
        "results/missing_modality_results.csv",
        {"Scenario", "C_index", "Delta_C_index"},
    ).rename(columns={"C_index": "C-index", "Delta_C_index": "Delta C-index"})
    data = data.set_index("Scenario").loc[list(SCENARIO_COLORS)].reset_index()
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    y = np.arange(len(data))
    for index, row in data.iterrows():
        color = SCENARIO_COLORS[row["Scenario"]]
        axes[0].scatter(row["C-index"], index, s=48, color=color, zorder=3)
        axes[0].annotate(
            f"{row['C-index']:.3f}",
            (row["C-index"], index),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )
        axes[1].barh(index, row["Delta C-index"], color=color, height=0.55)
        axes[1].annotate(
            f"{row['Delta C-index']:+.3f}",
            (row["Delta C-index"], index),
            xytext=(4 if row["Delta C-index"] >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if row["Delta C-index"] >= 0 else "right",
            va="center",
            fontsize=7,
        )
    axes[0].set_yticks(y, data["Scenario"])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.52, 0.62)
    axes[0].set_xticks([0.52, 0.56, 0.60])
    axes[0].xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axes[0].set_xlabel("Test C-index")
    axes[0].set_title("C-index", loc="left", pad=6)
    axes[1].axvline(0, color=PALETTE["gray"], linestyle="--", linewidth=1)
    axes[1].set_xlim(-0.045, 0.045)
    axes[1].set_xticks([-0.04, -0.02, 0, 0.02, 0.04])
    axes[1].xaxis.set_major_formatter(FormatStrFormatter("%+.2f"))
    axes[1].set_xlabel("Δ C-index")
    axes[1].set_title("Difference from all modalities", loc="left", pad=6)
    _style_axis(axes[0])
    _style_axis(axes[1])
    figure.suptitle("Missing-modality scenarios", x=0.06, ha="left", fontsize=11)
    _save_figure(figure, output_dir, "missing_modality", 7.2, 4.0)


def _plot_at_risk(root, output_dir):
    data = _read_csv(
        root,
        "KM_Number_At_Risk.csv",
        {"Months", "Patients_at_risk"},
    ).sort_values("Months")
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    axis.step(
        data["Months"],
        data["Patients_at_risk"],
        where="post",
        color=PALETTE["blue"],
        linewidth=2,
    )
    axis.scatter(data["Months"], data["Patients_at_risk"], color=PALETTE["blue"], s=28, zorder=3)
    axis.set_xlim(0, 60)
    axis.set_xticks(data["Months"])
    axis.set_xlabel("Months after 60-month landmark")
    axis.set_ylabel("Patients at risk")
    axis.set_title("Patients at risk over follow-up", loc="left", pad=8)
    axis.set_ylim(0, data["Patients_at_risk"].max() * 1.15)
    _style_axis(axis)
    _save_figure(figure, output_dir, "patients_at_risk", 7.2, 3.6)


def _plot_coefficients(root, output_dir, model):
    file_name = COEFFICIENT_FILES[model]
    data = _read_csv(
        root,
        f"results/{file_name}",
        {"Feature", "coef", "Absolute_Coefficient"},
    )
    data = data.sort_values("Absolute_Coefficient", ascending=False).head(15)
    data = data.sort_values("coef")
    labels = [format_feature_name(feature) for feature in data["Feature"]]
    colors = [
        PALETTE["orange"] if value >= 0 else PALETTE["blue"]
        for value in data["coef"]
    ]
    figure, axis = plt.subplots(figsize=(3.5, max(4.0, len(data) * 0.27)))
    y = np.arange(len(data))
    axis.barh(y, data["coef"], color=colors, height=0.72)
    axis.axvline(0, color=PALETTE["gray"], linestyle="--", linewidth=1)
    axis.set_yticks(y, labels)
    axis.set_xlabel("Cox coefficient")
    axis.set_title(f"Top Cox coefficients\n{model}", loc="left", pad=8)
    extent = max(abs(data["coef"].min()), abs(data["coef"].max()), 0.05) * 1.18
    axis.set_xlim(-extent, extent)
    _style_axis(axis)
    _save_figure(
        figure,
        output_dir,
        f"explainability_{model.lower().replace(' + ', '_').replace('-', '_').replace(' ', '_')}",
        3.5,
        max(4.0, len(data) * 0.27),
    )


def export_publication_figures(root=None, output_dir=None):
    root = Path(root) if root else Path(__file__).parent
    output_dir = Path(output_dir) if output_dir else PUBLICATION_DIR
    _configure_matplotlib()
    performance = _model_data(root)
    _plot_cohort(root, output_dir)
    _plot_performance(performance, output_dir)
    _plot_cross_validation(performance, output_dir)
    _plot_calibration(root, output_dir)
    _plot_missing_modality(root, output_dir)
    _plot_at_risk(root, output_dir)
    for model in MODEL_ORDER:
        _plot_coefficients(root, output_dir, model)
    return output_dir


def build_export_archive(extension, root=None):
    root = Path(root) if root else Path(__file__).parent
    if extension not in {"png", "pdf", "svg"}:
        raise ValueError("Publication export format must be png, pdf, or svg.")
    paths = sorted(PUBLICATION_DIR.glob(f"*.{extension}"))
    if not paths:
        raise FileNotFoundError(
            "Publication figures are not generated; run "
            "python scripts/export_publication_figures.py first."
        )
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zip_file:
        for path in paths:
            zip_file.write(path, arcname=path.name)
        if extension == "svg":
            architecture = root / "research_architecture" / "METABRIC_Architecture.svg"
            if architecture.is_file():
                zip_file.write(architecture, arcname="research_architecture.svg")
    return archive.getvalue()
