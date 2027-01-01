"""Fungsi bersama untuk EDA.ipynb dan train.ipynb."""
import io
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

AKAR = Path(__file__).resolve().parent
ZIP_GDHY = AKAR / "gdhy_v1.2_v1.3_20190128.zip"
CSV_ONI = AKAR / "oni_noaa.csv"
TAHUN = np.arange(1981, 2017)
BATAS_WAJAR = 15.0  # t/ha, rata-rata satu sel 0,5 derajat


# ── Data ─────────────────────────────────────────────────────────────

def muat_gdhy(folder="rice"):
    """Baca berkas tahunan langsung dari zip menjadi grid (time, lat, lon)."""
    grid = []
    with zipfile.ZipFile(ZIP_GDHY) as z:
        for th in TAHUN:
            isi = io.BytesIO(z.read(f"{folder}/yield_{th}.nc4"))
            with xr.open_dataset(isi, engine="h5netcdf") as ds:
                grid.append(ds["var"].load())
    da = xr.concat(grid, dim=pd.Index(TAHUN, name="time")).astype("float64")
    # bujur 0..360 menjadi -180..180 supaya kotak wilayah mudah dibaca
    return da.assign_coords(lon=(da.lon + 180) % 360 - 180).sortby("lon")


def bersihkan(da):
    """
    - Nilai 0 dijadikan kosong: penyelarasan GDHY mengganti hasil negatif dengan 0.
    - Sel yang pernah melewati BATAS_WAJAR dibuang seluruhnya. Memotong hanya
      tahun yang melewati batas akan membuang tahun panen tinggi secara selektif.
    """
    janggal = (da > BATAS_WAJAR).any("time")
    return da.where(da > 0).where(~janggal), janggal


def muat_oni():
    """ONI resmi NOAA/CPC. Baris = tahun, kolom = musim tiga bulanan."""
    return pd.read_csv(CSV_ONI, index_col="tahun")


def rata_area(da):
    return da.weighted(np.cos(np.deg2rad(da.lat))).mean(["lat", "lon"])


# ── Tren dan korelasi ────────────────────────────────────────────────

def tren_linear(Y, tahun=TAHUN, min_tahun=20):
    """
    OLS per kolom pada matriks (tahun, sel) yang boleh berisi NaN.
    Nilai p memakai jumlah pengamatan efektif AR(1) dari sisaan.
    """
    ada = np.isfinite(Y)
    n = ada.sum(0)
    x = np.where(ada, np.asarray(tahun, float)[:, None], np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        mx, my = np.nanmean(x, 0), np.nanmean(Y, 0)
        sxx = np.nansum((x - mx) ** 2, 0)
        b = np.nansum((x - mx) * (Y - my), 0) / sxx
        sisa = Y - (my + b * (x - mx))
        sse = np.nansum(sisa ** 2, 0)
        r1 = np.nansum(sisa[1:] * sisa[:-1], 0) / sse
        r1 = np.clip(r1, 0, 0.95)
        p_biasa = 2 * stats.t.sf(np.abs(b) / np.sqrt(sse / (n - 2) / sxx), n - 2)
        ne = np.maximum(n * (1 - r1) / (1 + r1), 3)
        p_ar1 = 2 * stats.t.sf(np.abs(b) / np.sqrt(sse / (ne - 2) / sxx), ne - 2)
    hasil = pd.DataFrame(dict(n=n, slope=b, p_biasa=p_biasa, p_ar1=p_ar1))
    hasil.loc[n < min_tahun, ["slope", "p_biasa", "p_ar1"]] = np.nan
    sisa[:, n < min_tahun] = np.nan
    return hasil, sisa


def benjamini_hochberg(p):
    """Nilai p yang sudah dikoreksi untuk banyak uji (FDR)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    urut = np.argsort(p[ok])
    naik = p[ok][urut] * ok.sum() / np.arange(1, ok.sum() + 1)
    isi = np.empty(ok.sum())
    isi[urut] = np.minimum(np.minimum.accumulate(naik[::-1])[::-1], 1)
    q[ok] = isi
    return q


def korelasi_ar1(x, y):
    """Korelasi Pearson; nilai p memakai jumlah tahun efektif."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    r = np.corrcoef(x, y)[0, 1]
    ar = np.corrcoef(x[1:], x[:-1])[0, 1] * np.corrcoef(y[1:], y[:-1])[0, 1]
    ne = min(len(x), len(x) * (1 - ar) / (1 + ar))
    t = r * np.sqrt((ne - 2) / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), ne - 2)


# ── Tabel untuk model ────────────────────────────────────────────────

def _rata_lalu(Y, lebar):
    """Rata-rata `lebar` tahun sebelum tahun t (tahun t tidak ikut)."""
    keluar = np.full_like(Y, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in range(1, len(Y)):
            keluar[t] = np.nanmean(Y[max(0, t - lebar):t], 0)
    return keluar


def _tren_lalu(Y, tahun, min_tahun=8):
    """Tren per sel yang dihitung hanya dari tahun sebelum t, lalu diteruskan ke t."""
    keluar = np.full_like(Y, np.nan)
    for t in range(min_tahun, len(Y)):
        hasil, _ = tren_linear(Y[:t], tahun[:t], min_tahun)
        ada = np.isfinite(Y[:t])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mx = np.nanmean(np.where(ada, tahun[:t, None], np.nan), 0)
            my = np.nanmean(Y[:t], 0)
        keluar[t] = my + hasil["slope"].to_numpy() * (tahun[t] - mx)
    return keluar


def tabel_model(da, oni):
    """Satu baris = satu sel pada satu tahun. Semua fitur berasal dari masa sebelum panen."""
    Y3 = da.values
    i, j = np.where(np.isfinite(Y3).any(0))
    Y = Y3[:, i, j]
    T, S = Y.shape
    geser = lambda k: np.vstack([np.full((k, S), np.nan), Y[:-k]])
    kolom = dict(lag1=geser(1), lag2=geser(2), lag3=geser(3),
                 rata3=_rata_lalu(Y, 3), rata5=_rata_lalu(Y, 5),
                 tren=_tren_lalu(Y, TAHUN))
    d = pd.DataFrame({k: v.ravel() for k, v in kolom.items()})
    d.insert(0, "hasil", Y.ravel())
    d.insert(0, "tahun", np.repeat(TAHUN, S))
    d.insert(0, "sel", np.tile(np.arange(S), T))
    d["lat"], d["lon"] = da.lat.values[i][d.sel], da.lon.values[j][d.sel]
    for musim in ("JJA", "NDJ"):
        d[f"oni_{musim}_lalu"] = oni[musim].reindex(d.tahun - 1).to_numpy()
    wajib = ["hasil", "lag1", "lag2", "lag3", "rata5", "tren"]
    return d.dropna(subset=wajib).reset_index(drop=True)


# ── Wilayah dan tampilan grafik ──────────────────────────────────────

# lat bawah, lat atas, lon kiri, lon kanan
WILAYAH = {
    "Indonesia dan Malaysia": (-11, 6, 95, 141),
    "Asia Tenggara daratan": (9, 24, 92, 110),
    "Filipina": (5, 19, 117, 127),
    "Asia Selatan": (5, 32, 68, 92),
    "Cina timur": (20, 35, 110, 123),
    "Afrika Barat": (4, 16, -17, 10),
    "Brasil": (-30, -5, -60, -38),
}
BIRU, JINGGA, TOSKA = "#257de0", "#f47230", "#00b894"
ABU, TINTA = "#9c9c9c", "#191919"
RAMP_BIRU = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DUA_ARAH = ["#dc3c3d", "#efefef", "#257de0"]


def potong(da, nama):
    a, b, c, d = WILAYAH[nama]
    return da.sel(lat=slice(a, b), lon=slice(c, d))


def gaya():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "figure.facecolor": "white", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": ABU, "axes.labelcolor": "#666666",
        "axes.titlelocation": "left", "axes.titleweight": "bold",
        "axes.titlesize": 11, "axes.grid": True, "grid.color": "#ebebeb",
        "axes.axisbelow": True, "xtick.color": "#666666",
        "ytick.color": "#666666", "text.color": TINTA,
        "legend.frameon": False, "lines.linewidth": 2})


def peta(ax, da, judul, label, cmap, vmin, vmax):
    """Peta grid tanpa pustaka peta tambahan; sel kosong dibiarkan putih."""
    im = ax.pcolormesh(da.lon, da.lat, da, cmap=cmap, vmin=vmin, vmax=vmax,
                       shading="nearest", rasterized=True)
    ax.set(title=judul, xlim=(-130, 155), ylim=(-42, 55),
           xlabel="Bujur", ylabel="Lintang")
    ax.set_facecolor("#fafafa")
    ax.figure.colorbar(im, ax=ax, shrink=0.8, pad=0.02, label=label)
