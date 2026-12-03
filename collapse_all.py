import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # no GUI, just save files
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

def linebroadening(rawdata,lb= 30):
    """
    Apply exponential line broadening to spectral data along the spectral (time-domain) axis.

    Parameters:
    - rawdata (numpy.ndarray): Input spectral data. Must contain an axis with size 2048.
    - lb (float, optional): Line broadening factor. Defaults to 30.

    Returns:
    - numpy.ndarray: Filtered data with exponential line broadening applied.
    """
    bw =  7936.5 # written in header 
    lb = lb
    # Find the spectral (time-domain) axis - the one with size 2048
    spec_axis = None
    for axis, size in enumerate(rawdata.shape):
        if size == 2048:
            spec_axis = axis
            break
    
    if spec_axis is None:
        raise ValueError("Could not find spectral axis with size 2048 in data shape", rawdata.shape)

    # Create time vector
    t = np.arange(rawdata.shape[spec_axis]) / bw
    
    # Create 1D exponential window
    apod_window_1d = np.exp(-t * np.pi * 2.0 * lb)
    
    # Build target shape: place the 1D window along spec_axis, size 1 for others
    target_shape = [1] * len(rawdata.shape)
    target_shape[spec_axis] = rawdata.shape[spec_axis]
    
    # Reshape 1D window for broadcasting
    apod_window = apod_window_1d.reshape(target_shape)
    
    # Apply filter
    filtered_data = rawdata * apod_window
    
    return filtered_data

# ---------- model ----------
def build_peaks(f0, gamma, t, phi0=0.0):
    """Unit-amplitude damped exponentials sharing one global phase phi0 (rad)."""
    env = np.exp(-gamma[:, None] * t[None, :])
    return np.exp(1j * phi0) * env * np.exp(2j * np.pi * f0[:, None] * t[None, :])

def residuals(pos_ppm, fwhm, phi0, D, t, carrier_ppm, MHz):
    f0 = (pos_ppm - carrier_ppm) * MHz
    P = build_peaks(f0, np.pi * fwhm, t) * np.exp(1j * phi0)   # (nPeaks, nPoints)

    # real-valued design matrix: stack Re and Im
    A = np.concatenate([P.real, P.imag], axis=1).T             # (2*nPoints, nPeaks)
    b = np.concatenate([D.real, D.imag], axis=1).T             # (2*nPoints, nScans)

    # non-negative real amplitudes
    from scipy.optimize import nnls
    a = np.column_stack([nnls(A, b[:, s])[0] for s in range(D.shape[0])])  # (nPeaks, nScans)

    res = D - a.T @ P
    return res, a, P

def fit_dataset(D, t, peaks, active, carrier_ppm, MHz,
                fwhm0=40.0, n_std=2, fwhm_bounds=(5.0, 150.0), phi0_init=0.0,n0 =8):
    """
    Fit all scans of one dataset with a sum of damped complex exponentials.

    Peak positions and widths are shared across all scans and optimized
    with bounded nonlinear least squares (scipy.optimize.least_squares).
    Amplitudes/phases are solved per scan inside the cost function
    (variable projection, see residuals).

    Parameters
    ----------
    D : ndarray, complex, shape (nScans, nPoints)
        FID data.
    t : ndarray, shape (nPoints,)
        Time axis in seconds.
    peaks : dict[str, tuple[float, float]]
        Peak name -> (prior position in ppm, prior std in ppm).
    active : list[str]
        Names of peaks to include in the fit (must be keys of `peaks`;
        unknown names are silently skipped).
    carrier_ppm : float
        Carrier offset in ppm.
    MHz : float
        Spectrometer frequency in MHz.
    fwhm0 : float, default 30.0
        Initial FWHM guess in Hz for all peaks.
    n_std : float, default 2
        Position bounds are prior position +/- n_std * prior std.
    fwhm_bounds : tuple(float, float), default (5.0, 150.0)
        Lower/upper bounds on FWHM in Hz.

    Returns
    -------
    df : pandas.DataFrame
        One row per (peak, scan) with columns: peak, scan_no, amplitude,
        phase (rad), pos_ppm, fwhm_Hz (both shared across scans), and
        ssq (sum of squared residuals of that scan).
    fit_info : dict
        names, k, P, fit (model FIDs), res (residual FIDs), pos_fit,
        fwhm_fit. Used for plotting.
    """
    
    #we optimize for the best positions and widths 

    D_full, t_full = D, t
    D, t = D[:, n0:], t[n0:]  

    #we define our peaks
    names = [p for p in active if p in peaks]
    pos0  = np.array([peaks[p][0] for p in names])
    std   = np.array([peaks[p][1] for p in names])
    nP    = len(names) # number of peaks

    def cost(params):
        pos, fwhm, phi0 = params[:nP], params[nP:2*nP], params[-1]
        res, _, _ = residuals(pos, fwhm, phi0, D, t, carrier_ppm, MHz)
        return np.concatenate([res.real.ravel(), res.imag.ravel()])

    x0    = np.concatenate([pos0, np.full(nP, fwhm0), [phi0_init]])
    lower = np.concatenate([pos0 - n_std * std, np.full(nP, fwhm_bounds[0]), [-np.pi]])
    upper = np.concatenate([pos0 + n_std * std, np.full(nP, fwhm_bounds[1]), [np.pi]])

    result = least_squares(cost, x0, bounds=(lower, upper), x_scale="jac")

    pos_fit, fwhm_fit, phi0_fit = result.x[:nP], result.x[nP:2*nP], result.x[-1]

    # amplitudes and fit quality from the truncated data
    res_trunc, k, _ = residuals(pos_fit, fwhm_fit, phi0_fit, D, t, carrier_ppm, MHz)
    ssq_per_scan = np.sum(np.abs(res_trunc) ** 2, axis=1)

    # evaluate the model on the FULL time axis, so all plot arrays have 2048 points
    f0 = (pos_fit - carrier_ppm) * MHz
    P_full = build_peaks(f0, np.pi * fwhm_fit, t_full) * np.exp(1j * phi0_fit)
    fit_full = k.T @ P_full
    res_full = D_full - fit_full

    rows = [dict(peak=name, scan_no=s,
                 amplitude=k[j, s], phase=phi0_fit,
                 pos_ppm=pos_fit[j], fwhm_Hz=fwhm_fit[j], ssq=ssq_per_scan[s])
            for j, name in enumerate(names) for s in range(D.shape[0])]

    fit_info = dict(names=names, k=k, P=P_full, fit=fit_full, res=res_full,
                    pos_fit=pos_fit, fwhm_fit=fwhm_fit, phi0_fit=phi0_fit)
    return pd.DataFrame(rows), fit_info

# ---------- plotting ----------
def to_spec(x):
    x = np.array(x, copy=True)
    x[..., 0] /= 2                          # first-point halving, plotting only
    return np.fft.fftshift(np.fft.fft(x, axis=-1), axes=-1)

def save_fit_plots(D, fit_info, dataset, SWH, MHz, carrier_ppm,
                   outdir="./fig/simplefit",spec_std = None):

    """
    Save one PNG per scan showing data, fit, components and residual.

    The top panel shows Re(spectrum) of the data (black), total fit (red)
    and each peak component. The bottom panel shows the residual. The
    x-axis is in ppm and inverted per NMR convention. Files are written to
    <outdir>/<dataset>/scan_XXX.png.

    Parameters
    ----------
    D : ndarray, complex, shape (nScans, nPoints)
        Data that was fitted.
    fit_info : dict
        Second return value of fit_dataset.
    dataset : str
        Dataset name (used for the subfolder and plot titles).
    SWH : float
        Spectral width in Hz (sampling rate of the FID).
    MHz : float
        Spectrometer frequency in MHz.
    carrier_ppm : float
        Carrier offset in ppm.
    outdir : str
        Base output directory (created if missing).
    """
    out = os.path.join(outdir, dataset)
    os.makedirs(out, exist_ok=True)

    N = D.shape[1]
    ppm = np.fft.fftshift(np.fft.fftfreq(N, 1 / SWH)) / MHz + carrier_ppm


    S_data = to_spec(D)
    S_fit  = to_spec(fit_info["fit"])
    S_res  = to_spec(fit_info["res"])
    names, k, P = fit_info["names"], fit_info["k"], fit_info["P"]

    for s in range(D.shape[0]):
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                      gridspec_kw=dict(height_ratios=[3, 1]))
        ax.plot(ppm, S_data[s].real, "k", lw=1, label="data")
        #ax.plot(ppm, S_data[s].imag, "gray", lw=1, label="data")
        ax.plot(ppm, S_fit[s].real, "b", lw=1.5, label="fit")
        #ax.plot(ppm, S_fit[s].imag, "b", lw=1, label="fit")
        if spec_std is not None:
            ax.fill_between(ppm, S_data[s].real - spec_std, S_data[s].real + spec_std,
                            color="gray", alpha=0.3, lw=0)

        for j, name in enumerate(names):
            comp = to_spec(k[j, s] * P[j]).real
            line, = ax.plot(ppm, comp, lw=0.7, alpha=0.7)
            i = np.argmin(np.abs(ppm - fit_info["pos_fit"][j]))
            ax.annotate(name, (ppm[i], comp[i]), xytext=(15, 15), textcoords="offset points",
                        ha="center", color=line.get_color(), fontsize=9)
        ax.set_ylabel("Re(spectrum) [a.u.]")

        ax.set_title(f"Quantification 31P Metabolites Experiment No. {s}")
        ax.legend(ncol=4, fontsize=8)

        axr.plot(ppm, S_res[s].real, "gray", lw=0.8)
        axr.set_ylabel("residual")
        axr.set_xlabel("chemical shift [ppm]")
        axr.invert_xaxis()                  # NMR convention (shared x)

        fig.tight_layout()
        fig.savefig(os.path.join(out, f"scan_{s:03d}.svg"), dpi=150)
        plt.close(fig)

def save_overlay_plot(D_all, D_mean, fit_info, dataset, SWH, MHz, carrier_ppm,
                      outdir="./fig/overlay", show_components=True):
    """
    One figure per dataset: all individual scans overlaid (colored by scan
    index), the mean spectrum (black), the fit of the mean (red), the fit
    components, and the residual of the mean in a lower panel.

    D_all  : (nScans, nPoints) complex FIDs, after shift correction + line broadening
    D_mean : (1, nPoints) complex FID that was actually fitted
    """
    os.makedirs(outdir, exist_ok=True)

    N = D_all.shape[1]
    ppm = np.fft.fftshift(np.fft.fftfreq(N, 1 / SWH)) / MHz + carrier_ppm

    S_all  = to_spec(D_all)                      # (nScans, nPoints)
    S_mean = to_spec(D_mean)[0]
    S_fit  = to_spec(fit_info["fit"])[0]
    S_res  = to_spec(fit_info["res"])[0]
    names, k, P = fit_info["names"], fit_info["k"], fit_info["P"]

    nS = S_all.shape[0]
    cmap = plt.get_cmap("viridis")

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1]))

    # all individual scans
    for s in range(nS):
        ax.plot(ppm, S_all[s].real, color=cmap(s / max(nS - 1, 1)), lw=0.6, alpha=0.5)

    # mean and fit
    ax.plot(ppm, S_mean.real, "k", lw=1.2, label=f"mean of {nS} scans")
    ax.plot(ppm, S_fit.real, "r", lw=1.8, label="average fit")

    if show_components:
        for j, name in enumerate(names):
            comp = to_spec(k[j, 0] * P[j]).real
            line, = ax.plot(ppm, comp, lw=0.8, alpha=0.8)
            i = np.argmin(np.abs(ppm - fit_info["pos_fit"][j]))
            ax.annotate(name, (ppm[i], comp[i]), xytext=(15, 15),
                        textcoords="offset points", ha="center",
                        color=line.get_color(), fontsize=9)

    # colorbar for scan index
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, nS - 1))
    fig.colorbar(sm, ax=[ax, axr], label="scan index", pad=0.01)

    ax.set_ylabel("Real Spectrum [a.u.]")
    #ax.set_title(f"{dataset}: all scans with average fit")
    ax.set_title(f"31P Spectrum of Cerebral Organoids")
    ax.legend(loc="upper left", fontsize=8)

    axr.plot(ppm, S_res.real, "gray", lw=0.8)
    axr.set_ylabel("residual (mean)")
    axr.set_xlabel("chemical shift [ppm]")
    axr.invert_xaxis()                           # NMR convention (shared x)

    fig.savefig(os.path.join(outdir, f"{dataset}_overlay.svg"), dpi=150)
    plt.close(fig)

def shift_scans(D, name):
    """
    Correct a frequency offset in selected scans by circularly shifting
    their spectra.

    Multiplying a FID by exp(2j*pi*bins*n/N) shifts its spectrum by `bins`
    spectral bins (one bin = SWH / N Hz). The shifts come from the global
    SHIFTS dict: keys are scan indices (0-based) or "all" for every scan.
    Datasets not listed in SHIFTS are returned unchanged.

    Parameters
    ----------
    D : ndarray, complex, shape (nScans, nPoints)
        FID data (not modified; a copy is returned).
    name : str
        Dataset name, used as the key into SHIFTS.

    Returns
    -------
    ndarray, complex, shape (nScans, nPoints)
        Shift-corrected FIDs.
    """

    SHIFTS = {
        "leupold_feb": {0: 0, 1: 340},
        "leupold_dec": {0: 340, 1: 0, "rest": 0},
        "fabio_november": {"all": -150},
    }

    D = D.copy()
    N = D.shape[1]
    n = np.arange(N)
    shifts = SHIFTS.get(name, {})
    for s, bins in shifts.items():
        phase = np.exp(2j * np.pi * bins * n / N)
        if s == "all":
            D *= phase
        elif s == "rest":
            listed = [k for k in shifts if isinstance(k, int)]
            rest = [i for i in range(D.shape[0]) if i not in listed]
            D[rest] *= phase
        else:
            D[s] *= phase
    return D

def plot_first3(D_raw, D_shift, name, SWH, MHz, carrier_ppm):
    ppm = np.fft.fftshift(np.fft.fftfreq(D_raw.shape[1], 1 / SWH)) / MHz + carrier_ppm
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)
    for ax, D, title in zip(axes, (D_raw, D_shift), ("raw", "shifted")):
        for s in range(3):
            M = np.abs(np.fft.fftshift(np.fft.fft(D[s])))
            ax.plot(ppm, M, lw=1, label=f"scan {s+1}")
        ax.set_title(f"{name} - {title}")
        ax.set_xlabel("ppm")
        ax.legend()
    axes[0].invert_xaxis()
    fig.tight_layout()
    #plt.show()
    plt.savefig(f'./fig/spectra_{name}')

# ---------- main ----------
def get_peaks(name):
    if name == "aga_november":
        return {
            "BATP": (-16,    0.3),
            "AATP": (-7.52,  0.3),
            "GATP": (-2.48,  0.3),
            "PI":   (5.02,   0.6),
            "PI2":  (3.5,    0.4),   # additional peak
            "PME":  (6.75,   0.3),
        }
    if name == "leupold_dec":
        return {
            "BATP": (-16,   0.3),
            "AATP": (-7.52, 0.3),
            "GATP": (-2.48, 0.3),
            "PI":   (5.02,  0.6),
        }
    return {
        "BATP": (-16,   0.3),
        "AATP": (-7.52, 0.3),
        "GATP": (-2.48, 0.3),
        "PI":   (5.02,  0.6),
        "PME":  (6.75,  0.3),
    }

def load_scans(name):
    """Load one dataset, apply scan selection and shift correction. Returns (nScans, 2048)."""
    D = np.load(f"./processed_data/fid_amares_{name}.npy").squeeze()

    if name in ("leupold_feb", "leupold_dec"):
        D = D[0:30, :]          # only 30 experiments, bc comparability + medium change happened
    if name == "aga_november":
        D = D[0:24, :]          # last few scans are only noise bc of removal of sample
    if name == "fabio_november":
        D = D[0:30, :]          # comparability

    return shift_scans(D, name)

def combine_by_scan_index(members, max_scans=30):
    """
    Average several experiments scan-by-scan (scan i of every experiment
    -> one combined scan i). Experiments with fewer scans just drop out
    of the average for the later indices.
    Returns (nScans, 2048), nScans <= max_scans.
    """
    arrays = [load_scans(m)[:max_scans] for m in members]
    n = max(a.shape[0] for a in arrays)

    total = np.zeros((n, arrays[0].shape[1]), dtype=complex)
    count = np.zeros(n)
    for a in arrays:
        total[:a.shape[0]] += a
        count[:a.shape[0]] += 1
    return total / count[:, None]

if __name__ == "__main__":

    '''SCRIPT THAT GENERATES A FIT FOR 3 Experiments averaged for Spectrum figure 1'''

    SWH, MHz, dead_time_s, carrier_ppm = 7936.507936507936, 162.04150323, 0.05e-3, -6
    FIG_DIR = "./fig/collapsedfit_all"
    OVERLAY_DIR = "./fig/collapsedfit_all"

    datasets = ["leupold_dec", "leupold_feb", "jojo_april", "aga_november", "fabio_november"]

    # extra jobs: several datasets averaged together into ONE spectrum
    GROUPS = {
        "combined_feb_jojo_aga": ["leupold_feb", "jojo_april", "aga_november"],
    }
    
    # peaks used for a group (PI2 is only in aga_november, so it is left out here)
    GROUP_PEAKS = {
        "BATP": (-16,   0.3),
        "AATP": (-7.52, 0.3),
        "GATP": (-2.48, 0.3),
        "PI":   (5.02,  0.6),
        "PME":  (6.75,  0.3),
    }

    # job name -> (list of source datasets, peaks, n0)
    jobs = {name: ([name], get_peaks(name), 2 if name == "leupold_dec" else 8)
            for name in datasets}
    for gname, members in GROUPS.items():
        jobs[gname] = (members, GROUP_PEAKS, 8)

    frames = []
    for job_name, (members, PEAKS, n0) in jobs.items():
        print(job_name, members, list(PEAKS))

        # stack all scans of all member datasets: (nScans_total, 2048)
        D = combine_by_scan_index(members)  

        D_all = linebroadening(D, 10)            # individual scans
        D = np.mean(D_all, axis=0)[None, :]      # (1, 2048), what gets fitted

        t = dead_time_s + np.arange(D.shape[1]) / SWH

        df, fit_info = fit_dataset(D, t, PEAKS, list(PEAKS), carrier_ppm, MHz, n0=n0)
        df.insert(0, "dataset", job_name)
        frames.append(df)

        save_overlay_plot(D_all, D, fit_info, job_name, SWH, MHz, carrier_ppm,
                          outdir=OVERLAY_DIR)
        print(f"{job_name}: {D_all.shape[0]} scans overlaid")

    frame_amplitudes = pd.concat(frames, ignore_index=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    frame_amplitudes.to_csv("./fit_outputs/collapsed_fit_all.csv", index=False)