# %% [markdown]
# # Signal Processing: Bond Yields
# 
# This investigation explores signal processing concepts applied to US bond yields. There is no clear objective with this investigation (its just an exploration). I am just interested in applying DSP techniques to interest rate data and seeing what comes of it!
# 
# ## Concepts Explored
# - Low-Pass Filters
#     - FIR (finite impulse response)
#     - Adaptive
#     - Graph-Spectral
# - High-Pass Filters
# - Band-Pass Filters
# - Fourier Analysis
# - Wavelet Analysis

# %% [markdown]
# # Download Data
# 
# The first section downloads data from FRED (Federal Reserve Economic Database). The maturity range is `3 months` to `10 years`. The dataset also includes the average `AAA` and `BAA` average corporate bond yields.

# %%
import matplotlib.pyplot as plt
import pandas as pd
from fredapi import Fred

import os
API_KEY = os.getenv("FRED_API_KEY", None)
if API_KEY is None:
    raise ValueError("Must provide FRED API key.")

plt.style.use("ggplot")

start_date = "1980-01-01"
end_date   = "2026-12-01"

yield_symbols = [
    "DGS3MO",       # 3-month Treasury constant maturity rate
    "DGS1",         # 1-year Treasury constant maturity rate
    "DGS5",         # 5-year Treasury constant maturity rate
    "DGS10",        # 10-year Treasury constant maturity rate
    "DAAA",         # Moody's seasoned Aaa corporate bond yield
    "DBAA",         # Moody's seasoned Baa corporate bond yield
]

fred = Fred(api_key=API_KEY)
yield_data = {}

# Download historical yields
for series_name in yield_symbols:
    print(f"Downloading {series_name} from FRED...")
    yield_data[series_name] = (
        fred.get_series(
            series_id=series_name,
            observation_start=start_date,
            observation_end=end_date,
        )
    )

# Convert and clean data
yield_data = pd.DataFrame(yield_data)
yield_data.dropna(inplace=True)

# %%
ax = yield_data.plot(figsize=(15, 8))
plt.title("Historical Yields")
plt.xlabel("Date")
plt.ylabel("Yield (%)")
plt.legend()
plt.show()

# %% [markdown]
# # Low-Pass Filters
# 
# Low-pass filters attenuate (reduce) high-frequency signal components and preserve the low-frequency content in the signal. Applied to financial timeseries, low-pass filters may preserve the cyclical trends and remove short term variability. Do low-pass filters filter noise effectively? Lets create a statistical test!
# 
# There are numerous types of low-pass filters (FIR, IIR, Adaptive, etc), but for the hypothesis test, I use a moving average which is a special case of a low-pass FIR filter. Given a window length $L$, 
# $$
# y_n = \frac{1}{L} \sum_{k=0}^{L-1} x_{n-k}
# $$
# 
# Its important to note that one of the primary differences is that the moving average has all coefficients of the filter set to $\frac{1}{L}$. 
# 
# The statistical test will use `DGS10` which is the *US 10-year rate* timeseries. Additionally, a rolling volatility will be used for computing the standard deviation. The hypothesis test is defined as:
# 
# $H_0: T \le 0$ <br>
# $H_A: T > 0 $
# 
# Where the test statisitc $T$ is
# $$
# T = log \bigg( \frac{\bar{\sigma_{R}}}{\bar{\sigma_{F}}} \bigg)
# $$
# 
# $T \le 0$ implies that the volatility of the raw timeseries is greater than that of the filtered timeseries.
# 
# Where $\bar{\sigma}$ is the mean rolling standard deviation over window $W$. If the mean standard deviation of the raw `DGS10` series is less than that of the filtered series, $T \le 0$, and the filter would have not reduced the noise of the timeseries dataset. The assumption is that the filter will materially reduce the noise.

# %%
# Compute the filter
yield_data["DGS10_ma"] = yield_data["DGS10"].rolling(window=200).mean()
yield_data = yield_data.dropna()

plt.figure(figsize=(15, 8))
plt.plot(yield_data["DGS10"], label="DGS10")
plt.plot(yield_data["DGS10_ma"], label="MA")
plt.title("DGS10 and MA Filter")
plt.xlabel("Date")
plt.legend()
plt.show()

# %%
import numpy as np 
import math

B = 100_000  # Number of test statistics
L = 150      # Block size
W = 20       # Volatility window

rng = np.random.default_rng(42)

sample_data = yield_data[["DGS10", "DGS10_ma"]].rolling(window=W).std().dropna()
data = sample_data.to_numpy()

N = len(data)
K = math.ceil(N / L)

# Compute the standard deviation
raw_std, filter_std = data.mean(axis=0)

# Observed test statistic
T_obs = np.log(raw_std / filter_std)

T_sample = np.empty(B)
for i in range(B):
    # Sample K blocks
    start_idx = rng.integers(0, N - L + 1, size=K)
    idxs = (start_idx[:, None] + np.arange(L)).flatten()[:N]

    block_sample = data[idxs]

    # Compute the bootstrap sample statistic
    t_raw_std, t_filter_std = block_sample.mean(axis=0)
    T_sample[i] = np.log(t_raw_std / t_filter_std)

# Create the null distribution
T_null = T_sample - T_obs
p_value = (1 + np.sum(T_null >= T_obs)) / (B + 1)

# Noise reduction
reduction = 100 * (1 - filter_std / raw_std)

print(f"Observed Test Statistic: {T_obs:.4f}")
print(f"p-value: {p_value:.4f}")
print(f"Noise Reduction: {reduction:.4f}%")

plt.figure(figsize=(12, 6))
plt.hist(T_null, bins=50, density=True)
plt.axvline(T_obs, color="black", label="Obs. Statistic")
plt.title("Bootstrap Distribution")
plt.legend()
plt.show()

# %% [markdown]
# At the $95\%$ confidence level, we can reject the null hypothesis and conclude that the moving average filter reducted the noise of the `DGS10` timeseries. This was expected, but what is interesting is that the moving average filter reduced the noise by over $80\%$. As can be seen in the timeseries graph with the filter, the long-term trends are preserved while the short-term noise is removed.
# 
# It is important to note, that the filter is lagging (the timeseries has directional moves before the filter computes the change). Another issue with the moving average filter is that it assumes constant signal and noise characteristics. Financial markets (including interest rates) tend to trend and generate regimes. One way to account for this is through adaptive low-pass filters.

# %% [markdown]
# ### Kaufman's Adaptive Moving Average (KAMA)
# 
# KAMA is a good choice for financial timeseries data because it does not use future periods in its calculation and adjusts the smoothing constant based on market noise. Other low-pass filters require a fixed lookback period, whereas KAMA dynamically shifts the cutoff frequncy based on the signal-to-noise ratio.
# 
# The core component of the KAMA filter is the recursive low-pass filter (viewed as an exponential moving average), defined as
# $$
# y_t = y_{t-1} + \alpha_t(x_t - y_{t-1})
# $$
# 
# Where: <br>
# - $x_t$ is the current timeseries value
# - $y_{t-1}$ is the previous filter value
# - $(x_t - y_{t-1})$ is the error between the timeseries and the previous filter
# - $\alpha_t$ is the dynamic smoothing parameter (percentage between $0$ and $1$)
# 
# The efficiency ratio helps determine $\alpha$
# $$
# ER_t = \frac{|x_t - x_{t-n}|}{\sum_{i=t-n+1}^t |x_i - x_{i-1}|}
# $$
# $$
# \alpha_t = [ER_t * (sc_{fast} - sc_{slow}) + sc_{slow}]^2
# $$
# 
# $sc$ are the smoothing constants for the filter defined with a number of periods.
# 
# In addition to the KAMA filter, the first and second derivatives are computed. The first derivative computes the velocity and the second derivative computes the acceleration.

# %%
from numpy.lib.stride_tricks import sliding_window_view

def kama_filter(
    series: pd.Series | np.ndarray,
    er_period: int = 15,
    fast_period: int = 3,
    slow_period: int = 45,
    in_bps: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes an adaptive low-pass KAMA filter along with its causal
    first derivative (velocity) and second derivative (acceleration)
    for daily Treasury yields.
    """

    timeseries = np.asarray(series, dtype=np.float64).ravel()
    n = len(timeseries)

    kama = np.full(n, np.nan)
    er_full = np.full(n, np.nan)
    velocity = np.full(n, np.nan)
    acceleration = np.full(n, np.nan)

    valid_mask = ~np.isnan(timeseries)

    # Insufficient data to compute filter
    if n <= er_period + 3 or not np.any(valid_mask):
        return kama, er_full, velocity, acceleration

    # Forward-fill gaps internally
    first_valid = int(np.argmax(valid_mask))
    clean = timeseries.copy()

    for i in range(first_valid + 1, n):
        if np.isnan(clean[i]):
            clean[i] = clean[i - 1]

    # Efficiency Ratio (ER)
    signal = np.abs(clean[er_period:] - clean[:-er_period])
    diffs = np.abs(np.diff(clean))

    noise = sliding_window_view(diffs, window_shape=er_period).sum(axis=1)

    er = np.divide(signal, noise, out=np.zeros_like(signal), where=noise > 0)
    er_full[er_period:] = er

    # Dynamic Smoothing Constant (alpha)
    sc_fast = 2.0 / (fast_period + 1.0)
    sc_slow = 2.0 / (slow_period + 1.0)
    alpha = (er * (sc_fast - sc_slow) + sc_slow) ** 2

    # low-pass KAMA filter
    start_idx = first_valid + er_period
    if start_idx + 3 >= n:
        return kama, velocity, acceleration

    kama[start_idx] = clean[start_idx]
    for i in range(start_idx + 1, n):
        a = alpha[i - er_period]
        kama[i] = kama[i - 1] + a * (clean[i] - kama[i - 1])

    # First derivative (velocity)
    v_start = start_idx + 2
    velocity[v_start:] = (
        3.0 * kama[v_start:]
        - 4.0 * kama[v_start - 1 : -1]
        + kama[v_start - 2 : -2]
    ) / 2.0

    # Second derivative (acceleration)
    a_start = start_idx + 3
    acceleration[a_start:] = (
        2.0 * kama[a_start:]
        - 5.0 * kama[a_start - 1 : -1]
        + 4.0 * kama[a_start - 2 : -2]
        - kama[a_start - 3 : -3]
    )

    # Convert from % to basis points (1% = 100 bps)
    if in_bps:
        velocity *= 100.0
        acceleration *= 100.0

    kama[~valid_mask] = np.nan
    velocity[~valid_mask] = np.nan
    acceleration[~valid_mask] = np.nan

    return kama, er_full, velocity, acceleration


# %%
(
    yield_data["DGS10_kama"],
    yield_data["DGS10_kama_er"],
    yield_data["DGS10_kama_vel"],
    yield_data["DGS10_kama_acc"],
) = kama_filter(yield_data["DGS10"], fast_period=5, slow_period=20)

fig, axs = plt.subplots(nrows=2, ncols=1, figsize=(15, 10))

axs[0].plot(yield_data["DGS10"], label="DGS10")
axs[0].plot(yield_data["DGS10_kama"], label="KAMA")
axs[0].set_title("DGS10 and KAMA Filter")
axs[0].legend()
axs[1].plot(yield_data["DGS10_kama_vel"], label="KAMA Velocity", color="cyan", alpha=0.5)
axs[1].plot(yield_data["DGS10_kama_acc"], label="KAMA Acceleration", color="magenta", alpha=0.5)
axs[1].set_title("KAMA Velocity and Acceleration")
axs[1].legend()
plt.show()

# %%
# PLot the acceleration against velocity
fig, ax = plt.subplots(figsize=(10, 8))
sc = ax.scatter(
    yield_data["DGS10_kama_vel"],
    yield_data["DGS10_kama_acc"],
    c=yield_data["DGS10_kama_er"],
    cmap="viridis",
    alpha=0.5,
    s=10
)

ax.axhline(0, color="black", linestyle="--")
ax.axvline(0, color="black", linestyle="--")
ax.set_xlabel("Velocity")
ax.set_ylabel("Acceleration")
fig.colorbar(sc, label="Efficiency Ratio")
plt.show()


