"""
Script to generate multi‑dimensional data visualizations for the
CMP_SC‑8630 data visualization assignment.  The script loads three
real‑world datasets related to climate and hydrology and produces
visualizations that explore patterns across multiple variables and
dimensions.  The resulting figures are saved to the ``output``
directory.  The datasets used here include:

* ``weather_data.csv`` – daily weather observations for multiple
  cities in New Zealand (2016–2017) containing temperature,
  humidity, wind, pressure and precipitation variables.  Source:
  mosaicData package within the Rdatasets collection.
* ``global_temp.csv`` – NASA Goddard Institute for Space Studies
  (GISTEMP) global land–ocean temperature anomalies from 1880 to
  2025.  Monthly anomalies relative to the 1951–1980 baseline are
  provided.  Source: NASA GISS via data.giss.nasa.gov.
* ``minnesota_weather.csv`` – monthly weather summary for six
  Minnesota agricultural sites (1927–1936) including cooling and
  heating degree days, precipitation and temperature extremes.
  Source: agridat package within Rdatasets.

The visualizations include heatmaps, scatter plots and line charts
to illustrate how variables such as temperature, humidity and
precipitation vary over time and across different locations.
"""

import os
from typing import List

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
import numpy as np
from pathlib import Path


def ensure_output_dir(path: str) -> None:
    """Ensure that the output directory exists."""
    os.makedirs(path, exist_ok=True)


def plot_weather_heatmap(df: pd.DataFrame, outdir: str) -> str:
    """Create a heatmap of average temperature by city and month.

    Parameters
    ----------
    df : pandas.DataFrame
        Weather data with columns ``city``, ``month`` and ``avg_temp``.
    outdir : str
        Directory to write the output image.

    Returns
    -------
    str
        Path to the saved figure.
    """
    # TODO: Students implement this function to generate "weather_heatmap.png"
    #
    # Instructions:
    df["month"] = df["month"].astype(int)

    # 1. Compute the average monthly temperature for each city
    avg_temp_by_city_month = (
        df.groupby(["city", "month"])["avg_temp"]
          .mean()
    )

    # 2. Pivot the result:
    #    city = index, month = columns, avg_temp = values
    heatmap_data = avg_temp_by_city_month.unstack("month")

    # 3. Ensure months are sorted from 1 to 12
    heatmap_data = heatmap_data.reindex(columns=range(1, 13))

    # 4. Create heatmap
    plt.figure(figsize=(10, 4))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap="coolwarm",
        cbar_kws={"label": "Average temperature"}
    )

    # 5. Set title and labels
    plt.title("Average monthly temperature by city")
    plt.xlabel("Month")
    plt.ylabel("City")

    # 6. Save figure
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    saved_path = outdir / "weather_heatmap.png"

    plt.tight_layout()
    plt.savefig(saved_path, dpi=300, bbox_inches="tight")
    plt.close()

    return str(saved_path)

def plot_weather_scatter(df: pd.DataFrame, outdir: str) -> str:
    """Create a scatter plot exploring relationships between humidity,
    temperature and precipitation.

    Each point represents a daily observation.  The x‑axis shows
    average humidity, the y‑axis shows average temperature in Fahrenheit,
    the marker size encodes precipitation and colour encodes the city.
    Separate legends are provided for city and precipitation to avoid
    overlap.

    Parameters
    ----------
    df : pandas.DataFrame
        Weather data with columns ``avg_humidity``, ``avg_temp``,
        ``precip`` and ``city``.
    outdir : str
        Directory to write the output image.

    Returns
    -------
    str
        Path to the saved figure.
    """
    # TODO: Students implement this function to generate "weather_scatter.png"
    #
    # Instructions:
    # 1. Clean the 'precip' column by converting it to numeric (coercing errors to NaN) and filling missing values with 0.0.
    # 2. Set up the figure with figsize=(9, 6).
    # 3. Set a marker size range, e.g., size_range = (20, 300).
    # 4. Generate a scatter plot using seaborn.scatterplot():
    #    - x-axis: "avg_humidity" (Label: "Average relative humidity (%)")
    #    - y-axis: "avg_temp" (Label: "Average temperature (°F)")
    #    - hue: "city"
    #    - size: "precip" with sizes=size_range
    #    - Use alpha=0.65 for transparency
    #    - Hide the default legend to draw custom separate legends (legend=False)
    # 5. Create a custom legend for the cities (hue):
    #    - Draw circles with corresponding colors using matplotlib.lines.Line2D.
    #    - Place it at loc="upper left", bbox_to_anchor=(1.02, 1.0) with title "City".
    # 6. Create a custom legend for precipitation sizes (size):
    #    - Choose representative quantiles/values of precip (e.g. 4 values from 0 to max).
    #    - Use plt.scatter() with proportional sizes mapped using np.interp to size_range.
    #    - Place it at loc="lower left", bbox_to_anchor=(1.02, 0.0) with title "Precipitation".
    # 7. Add title "Daily weather: temperature vs humidity with precipitation (size)".
    # 8. Save the figure as "weather_scatter.png" in outdir (using 300 dpi and tight layout) and return the saved file path.

    plot_df = df.copy()

    # 1. Clean precipitation values
    plot_df["precip"] = pd.to_numeric(plot_df["precip"], errors="coerce").fillna(0.0)

    # 2. Set up the figure
    plt.figure(figsize=(9, 6))
    ax = plt.gca()

    # 3. Marker size range
    size_range = (20, 300)

    # Use a stable color mapping for city legend
    cities = sorted(plot_df["city"].dropna().unique())
    palette = sns.color_palette(n_colors=len(cities))
    city_colors = dict(zip(cities, palette))

    # 4. Scatter plot
    sns.scatterplot(
        data=plot_df,
        x="avg_humidity",
        y="avg_temp",
        hue="city",
        size="precip",
        sizes=size_range,
        palette=city_colors,
        alpha=0.65,
        legend=False,
        ax=ax,
    )

    ax.set_xlabel("Average relative humidity (%)")
    ax.set_ylabel("Average temperature (°F)")

    # 5. Custom city legend
    city_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            label=city,
            markerfacecolor=city_colors[city],
            markeredgecolor=city_colors[city],
            markersize=8,
        )
        for city in cities
    ]

    city_legend = ax.legend(
        handles=city_handles,
        title="City",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
    )
    ax.add_artist(city_legend)

    # 6. Custom precipitation-size legend
    max_precip = plot_df["precip"].max()
    if max_precip > 0:
        precip_values = np.linspace(0, max_precip, 4)
    else:
        precip_values = np.array([0.0])

    def map_precip_to_size(value: float) -> float:
        if max_precip <= 0:
            return float(size_range[0])
        return float(np.interp(value, [0, max_precip], size_range))

    precip_handles = [
        plt.scatter(
            [],
            [],
            s=map_precip_to_size(value),
            color="gray",
            alpha=0.65,
            label=f"{value:.2g}",
        )
        for value in precip_values
    ]

    ax.legend(
        handles=precip_handles,
        title="Precipitation",
        loc="lower left",
        bbox_to_anchor=(1.02, 0.0),
    )

    # 7. Title
    ax.set_title("Daily weather: temperature vs humidity with precipitation (size)")

    # 8. Save figure
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    saved_path = outdir / "weather_scatter.png"

    plt.tight_layout()
    plt.savefig(saved_path, dpi=300, bbox_inches="tight")
    plt.close()

    return str(saved_path)


def plot_global_temp_heatmap(df: pd.DataFrame, outdir: str) -> str:
    """Create a heatmap of global temperature anomalies by year and month.

    Parameters
    ----------
    df : pandas.DataFrame
        Global temperature anomalies where rows correspond to years and
        columns to months (Jan–Dec).  The DataFrame should include
        numeric values for anomalies.  Missing values are allowed and
        will appear as blank cells.
    outdir : str
        Directory to write the output image.

    Returns
    -------
    str
        Path to the saved figure.
    """
    # TODO: Students implement this function to generate "global_temp_heatmap.png"
    #
    # Instructions:
    # 1. Reshape the dataframe from wide to long format using pandas.melt():
    #    - Keep 'Year' as id_vars, and months 'Jan' to 'Dec' as value_vars.
    #    - Name the variable column "Month" and value column "Anomaly".
    # 2. Map Month abbreviations to month numbers (1 to 12) so they are sorted chronologically.
    # 3. Pivot the long dataframe back to a matrix with 'Year' as index, 'MonthNum' as columns, and 'Anomaly' as values.
    # 4. Ensure the matrix is sorted by year index in ascending order.
    # 5. Set up the figure with figsize=(10, 8).
    # 6. Draw a heatmap using seaborn.heatmap():
    #    - Use colormap 'coolwarm'
    #    - Set colormap limits to vmin=-1.5 and vmax=1.5
    #    - Set cbar_kws with label "Temperature anomaly (°C relative to 1951–1980)"
    #    - Set linewidths=0 and linecolor="white"
    # 7. Customize x-ticks to display month abbreviations ('Jan' to 'Dec') rotated by 45 degrees.
    # 8. Set title "Global land–ocean temperature anomalies (1880–2025)", xlabel "Month", and ylabel "Year".
    # 9. Save the figure as "global_temp_heatmap.png" in outdir (using 300 dpi and tight layout) and return the saved file path.

    # 1. Reshape from wide to long format
    month_names = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]

    temp_long = pd.melt(
        df,
        id_vars="Year",
        value_vars=month_names,
        var_name="Month",
        value_name="Anomaly",
    )

    # 2. Map month abbreviations to month numbers
    month_to_num = {month: i + 1 for i, month in enumerate(month_names)}
    temp_long["MonthNum"] = temp_long["Month"].map(month_to_num)

    # 3. Pivot back to matrix form
    heatmap_data = temp_long.pivot(
        index="Year",
        columns="MonthNum",
        values="Anomaly",
    )

    # 4. Sort by year
    heatmap_data = heatmap_data.sort_index()

    # 5. Set up figure
    plt.figure(figsize=(10, 8))
    ax = plt.gca()

    # 6. Draw heatmap
    sns.heatmap(
        heatmap_data,
        cmap="coolwarm",
        vmin=-1.5,
        vmax=1.5,
        cbar_kws={"label": "Temperature anomaly (°C relative to 1951–1980)"},
        linewidths=0,
        linecolor="white",
        ax=ax,
    )

    # 7. Month labels
    ax.set_xticklabels(month_names, rotation=45, ha="right")

    # 8. Titles and labels
    ax.set_title("Global land–ocean temperature anomalies (1880–2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Year")

    # 9. Save figure
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    saved_path = outdir / "global_temp_heatmap.png"

    plt.tight_layout()
    plt.savefig(saved_path, dpi=300, bbox_inches="tight")
    plt.close()

    return str(saved_path)


def plot_minnesota_precip_line(df: pd.DataFrame, outdir: str) -> str:
    """Create a line chart of monthly precipitation by site over time.

    This figure shows how precipitation varies across the six Minnesota
    sites from 1927 to 1936.  Each line corresponds to a site and
    month; values are aggregated by year and month.

    Parameters
    ----------
    df : pandas.DataFrame
        Minnesota weather data with columns ``site``, ``year``, ``mo`` (month) and
        ``precip``.
    outdir : str
        Directory to write the output image.

    Returns
    -------
    str
        Path to the saved figure.
    """
    # TODO: Students implement this function to generate "minnesota_precip_line.png"
    #
    # Instructions:
    # 1. Create a datetime column named 'date' combining 'year' and 'mo' (month) with day set to 1.
    # 2. Set up the figure with figsize=(10, 6).
    # 3. Create a line plot using seaborn.lineplot():
    #    - x-axis: "date" (Label: "Year")
    #    - y-axis: "precip" (Label: "Precipitation (inches)")
    #    - hue: "site"
    # 4. Set title "Monthly precipitation by Minnesota site (1927–1936)".
    # 5. Place the legend outside the plot box on the upper right: bbox_to_anchor=(1.05, 1), loc="upper left", title="Site".
    # 6. Save the figure as "minnesota_precip_line.png" in outdir (using 300 dpi and tight layout) and return the saved file path.

    plot_df = df.copy()

    # 1. Create datetime column
    plot_df["date"] = pd.to_datetime(
        {
            "year": plot_df["year"].astype(int),
            "month": plot_df["mo"].astype(int),
            "day": 1,
        }
    )

    # If there are repeated observations per site/month, aggregate them
    plot_df = (
        plot_df.groupby(["site", "date"], as_index=False)["precip"]
        .mean()
        .sort_values("date")
    )

    # 2. Set up figure
    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    # 3. Line plot
    sns.lineplot(
        data=plot_df,
        x="date",
        y="precip",
        hue="site",
        ax=ax,
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Precipitation (inches)")

    # 4. Title
    ax.set_title("Monthly precipitation by Minnesota site (1927–1936)")

    # 5. Legend outside plot
    ax.legend(
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
        title="Site",
    )

    # 6. Save figure
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    saved_path = outdir / "minnesota_precip_line.png"

    plt.tight_layout()
    plt.savefig(saved_path, dpi=300, bbox_inches="tight")
    plt.close()

    return str(saved_path)


def main() -> List[str]:
    """Run all visualizations and return a list of generated file paths."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    out_dir = os.path.join(base_dir, "output")
    ensure_output_dir(out_dir)
    figures: List[str] = []

    # Load and plot weather data
    weather_path = os.path.join(data_dir, "weather_data.csv")
    weather_df = pd.read_csv(weather_path)
    # Plot heatmap and scatter
    figures.append(plot_weather_heatmap(weather_df, out_dir))
    figures.append(plot_weather_scatter(weather_df, out_dir))

    # Load and plot global temperature anomalies
    global_path = os.path.join(data_dir, "global_temp.csv")
    global_df = pd.read_csv(global_path, skiprows=1)
    # Replace *** with NA and convert to numeric
    global_df = global_df.replace("***", pd.NA)
    for col in global_df.columns[1:]:
        global_df[col] = pd.to_numeric(global_df[col], errors="coerce")
    figures.append(plot_global_temp_heatmap(global_df, out_dir))

    # Load and plot Minnesota weather data
    minn_path = os.path.join(data_dir, "minnesota_weather.csv")
    minn_df = pd.read_csv(minn_path)
    figures.append(plot_minnesota_precip_line(minn_df, out_dir))
    return figures


if __name__ == "__main__":
    generated = main()
    print("Generated figures:")
    for path in generated:
        print(path)
