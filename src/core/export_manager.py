import logging
import os
import shutil
import time
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.io import wavfile

logger = logging.getLogger("vesperflow")

# ---------------------------------------------------------------------------
# Vectorized CSV formatting helpers
# ---------------------------------------------------------------------------
# Every field is rendered into an (N, width) uint8 matrix of ASCII bytes, right-
# aligned and left-padded with 0x00. Fields and separators are stacked side by
# side, the matrix is flattened and the 0x00 padding is dropped, so the whole
# CSV chunk is produced with integer numpy operations (no per-cell Python work).
_PAD = 0
_DIGITS0 = ord("0")


def _int_field(q, neg, min_digits=1, frac_digits=0, nan=None):
    """
    ASCII matrix for integers q >= 0 (int64), optionally rendered as fixed-point
    with `frac_digits` decimals, a leading '-' where `neg`, and blank where `nan`.
    """
    n = q.shape[0]
    total_min = max(min_digits, frac_digits + 1)
    max_q = int(q.max()) if n else 0
    n_dig = max(total_min, len(str(max_q)))
    width = n_dig + (1 if frac_digits else 0) + 1  # digits + '.' + sign
    out = np.full((n, width), _PAD, dtype=np.uint8)

    # number of significant digits per value (at least total_min)
    sig = np.full(n, 1, dtype=np.int64)
    p = 10
    while p <= max_q:
        sig += (q >= p)
        p *= 10
    sig = np.maximum(sig, total_min)

    col = width - 1
    rem = q.copy()
    for k in range(n_dig):
        if frac_digits and k == frac_digits:
            out[:, col] = ord(".")
            col -= 1
        digit = (rem % 10).astype(np.uint8) + _DIGITS0
        out[:, col] = np.where(k < sig, digit, _PAD)
        rem //= 10
        col -= 1
    # sign goes directly left of the most significant digit
    if neg is not None and neg.any():
        sign_col = width - 1 - sig - (1 if frac_digits else 0)
        rows = np.nonzero(neg)[0]
        out[rows, sign_col[rows]] = ord("-")
    if nan is not None and nan.any():
        out[nan] = _PAD
    return out


def _format_fixed_column(series, decimals):
    """
    Vectorized equivalent of `"" if isnan(x) else f"{x:.{decimals}f}"`.
    Falls back to Python formatting if a corrupt packet contains inf or huge
    values that would overflow int64 scaling.
    """
    x = series.to_numpy(dtype=np.float64, na_value=np.nan)
    nan = np.isnan(x)
    scale = 10 ** decimals
    finite_non_nan = ~nan & np.isfinite(x)

    if np.any(~nan & ~np.isfinite(x)) or (
        finite_non_nan.any() and float(np.max(np.abs(x[finite_non_nan]))) * scale >= 1e15
    ):
        vals = [("" if np.isnan(v) else f"{v:.{decimals}f}") for v in x]
        width = max((len(v) for v in vals), default=0) or 1
        return np.array([v.encode("ascii") for v in vals], dtype=f"S{width}").view(np.uint8).reshape(-1, width)

    q = np.rint(np.abs(np.where(nan, 0.0, x)) * scale).astype(np.int64)
    return _int_field(q, np.signbit(x) & ~nan, frac_digits=decimals, nan=nan)


def _format_int_column(series, min_digits=1):
    arr = series.to_numpy()
    if np.issubdtype(arr.dtype, np.floating) and np.isnan(arr).any():
        nan = np.isnan(arr)
        v = np.where(nan, 0.0, arr).astype(np.int64)
        return _int_field(np.abs(v), (v < 0) & ~nan, min_digits=min_digits, nan=nan)
    v = arr.astype(np.int64)
    return _int_field(np.abs(v), v < 0, min_digits=min_digits)

# "YYYY-MM-DDTHH:MM:SS.mmm" -> "DD/MM/YYYY HH:MM:SS.mmm"
_ISO_TO_DMY = [8, 9, 7, 5, 6, 4, 0, 1, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

def _format_time_column(series):
    """Vectorized strftime("%d/%m/%Y %H:%M:%S") + "." + truncated milliseconds."""
    vals = series.to_numpy().astype("datetime64[ms]")
    nat = np.isnat(vals)
    safe_vals = np.where(nat, np.datetime64("1970-01-01T00:00:00.000", "ms"), vals)
    iso = np.datetime_as_string(safe_vals, unit="ms")
    mat = iso.astype("S23").view(np.uint8).reshape(-1, 23)[:, _ISO_TO_DMY].copy()
    mat[:, [2, 5]] = ord("/")
    mat[:, 10] = ord(" ")
    if nat.any():
        mat[nat] = _PAD
    return mat


def _format_generic_column(series):
    """Fallback for unexpected columns: Python str() per value (blank for NaN)."""
    vals = [("" if pd.isna(v) else str(v)) for v in series.to_numpy()]
    width = max((len(v.encode()) for v in vals), default=0) or 1
    arr = np.array([v.encode() for v in vals], dtype=f"S{width}")
    mat = arr.view(np.uint8).reshape(-1, width)
    # numpy pads 'S' strings on the right with 0x00 -> already droppable padding
    return mat


def _rows_to_bytes(fields, eol: bytes) -> bytes:
    n = fields[0].shape[0]
    sep = np.full((n, 1), ord(","), dtype=np.uint8)
    end = np.frombuffer(eol, dtype=np.uint8)[None, :].repeat(n, axis=0)
    pieces = []
    for i, f in enumerate(fields):
        if i:
            pieces.append(sep)
        pieces.append(f)
    pieces.append(end)
    mat = np.hstack(pieces).ravel()
    return mat[mat != _PAD].tobytes()


class ExportManager:
    def __init__(self, processed_root):
        self.processed_root = processed_root
        self.structure = {
            "gps": os.path.join(processed_root, "gps"),
            "imu": os.path.join(processed_root, "imu"),
            "aud": os.path.join(processed_root, "aud"),
        }

        for path in self.structure.values():
            os.makedirs(path, exist_ok=True)

    def save_session_metadata(self, meta, end_time=None, time_stamps=None):
        """
        Saves the sidecar .txt file.
        Formats Configs and Bitmask as Hexadecimal to match the VesperApp output.
        """

        # --- Construct Filename and Path ---
        try:
            time_fmt = "%Y%m%d_%H%M%S"
            start_str = meta["Start_Time"].strftime(time_fmt)

            if end_time:
                end_str = end_time.strftime(time_fmt)
                txt_filename = f"{start_str}-{end_str}_{meta['DeviceID']}.txt"
            else:
                txt_filename = f"{start_str}_{meta['DeviceID']}.txt"

        except AttributeError:
            logger.error(f"Metadata error: Start_Time missing.")
            return

        if meta["Sensor"] == "IMU10":
            meta_dir = os.path.join(self.structure["imu"], "metadata")
        elif meta["Sensor"] == "SPH0641":
            meta_dir = os.path.join(self.structure["aud"], "metadata")
        else:
            return

        os.makedirs(meta_dir, exist_ok=True)

        txt_path = os.path.join(meta_dir, txt_filename)

        if os.path.exists(txt_path):
            return

        lines = [
            f"DeviceID:{meta['DeviceID']:X}"
            if isinstance(meta["DeviceID"], int)
            else f"DeviceID:{meta['DeviceID']}",
            f"HWID:{meta['HWID']:X}",
            f"FWID:{meta['FWID']:X}",
            f"Sensor:{meta['Sensor']}",
            f"SampleRate:{meta['SampleRate']}",
            f"WinRate:{meta['WinRate']}",
            f"WinLen:{meta['WinLen']}",
            f"Config0:{meta['Config0']:X}",
            f"Config1:{meta['Config1']:X}",
            f"Config2:{meta['Config2']:X}",
            f"Config3:{meta['Config3']:X}",
            f"Bitmask:{meta['Bitmask']:X}",
        ]

        # Header_B136: per-session byte at offset 136 of the binary header.
        # Stable across all files in a recording session; mirrored in the
        # trailer's B8. Exact meaning undocumented — logged for future analysis.
        # Leading theory: per-session configuration preset or schedule slot index.
        # Alternatives: session sequence counter, firmware state flag,
        #               schedule/program index, Cell-Guide internal field.
        b136 = meta.get("Header_B136")
        if isinstance(b136, int):
            lines.append(f"Header_B136:{b136:02X}")
        else:
            lines.append("Header_B136:N/A")

        # Trailer fields — only present for files with a valid (non-truncated) trailer.
        # Trailer_B7: varies between files within the same session. Exact meaning
        # undocumented — possibly a counter or checksum.
        # Trailer_B8: mirrors Header_B136 in well-formed files.
        if "Trailer_B7" in meta and isinstance(meta["Trailer_B7"], int):
            lines.append(f"Trailer_B7:{meta['Trailer_B7']:02X}")
        if "Trailer_B8" in meta and isinstance(meta["Trailer_B8"], int):
            lines.append(f"Trailer_B8:{meta['Trailer_B8']:02X}")

        # --- SCHEDULE-AWARE TRUNCATION LOGIC: Explicitly log if the trailer was found and the resulting recording status
        if "Trailer_Present" in meta:
            lines.append(f"Trailer_Present:{meta['Trailer_Present']}")
        if "Recording_Status" in meta:
            lines.append(f"Recording_Status:{meta['Recording_Status']}")

        # Fallback for older parser versions or audio files that still use the boolean
        elif meta.get("Truncated"):
            lines.append("Truncated:TRUE")

        # Append Audio Drift Timestamps (If present)
        if time_stamps and isinstance(time_stamps, list) and len(time_stamps) > 0:
            lines.append("")
            lines.append("=== EMBEDDED BLOCK TIMESTAMPS (Audio Drift Check) ===")
            for i, ts in enumerate(time_stamps):
                lines.append(f"Block_{i + 1}: {ts}")

        try:
            with open(txt_path, "w") as f:
                f.write("\n".join(lines))
        except Exception as e:
            logger.error(f"Failed to write metadata txt: {e}")

    def save_imu_csv(self, dataframe, uid=None):
            """
            Saves the IMU DataFrame in chunks so large sessions never lock the GIL
            or freeze the CLI spinner.
            """
            if dataframe is None or dataframe.empty:
                return False

            output_path = None
            try:
                start_dt = dataframe["Time"].iloc[0]
                end_dt = dataframe["Time"].iloc[-1]

                time_fmt_file = "%Y%m%d_%H%M%S"
                new_filename = f"{start_dt.strftime(time_fmt_file)}-{end_dt.strftime(time_fmt_file)}_{uid}.csv"
                output_path = os.path.join(self.structure["imu"], new_filename)

                col_formats = {
                    "Acc X [mg]": 3,
                    "Acc Y [mg]": 3,
                    "Acc Z [mg]": 3,
                    "Gyro X [mdps]": 2,
                    "Gyro Y [mdps]": 2,
                    "Gyro Z [mdps]": 2,
                    "Mag X [mGauss]": 1,
                    "Mag Y [mGauss]": 1,
                    "Mag Z [mGauss]": 1,
                    "Temperature [C]": 2,
                    "Bar Pressure [hPa]": 0,
                }

                chunk_size = 250_000
                total_rows = len(dataframe)
                columns = list(dataframe.columns)
                eol = os.linesep  # same line terminator pandas.to_csv used before

                # Fully vectorized formatting into a byte matrix (no per-cell Python
                # lambdas / per-row strftime). Output is byte-identical to the previous
                # f"{x:.{d}f}" + strftime + DataFrame.to_csv implementation.
                eol_b = eol.encode()
                with open(output_path, "wb") as fh:
                    fh.write((",".join(columns) + eol).encode("utf-8"))

                    for start_idx in range(0, total_rows, chunk_size):
                        chunk = dataframe.iloc[start_idx : start_idx + chunk_size]

                        fields = []
                        for col in columns:
                            if col == "Time":
                                fields.append(_format_time_column(chunk[col]))
                            elif col == "Millisecond":
                                fields.append(_format_int_column(chunk[col], min_digits=3))
                            elif col in col_formats:
                                fields.append(_format_fixed_column(chunk[col], col_formats[col]))
                            elif pd.api.types.is_integer_dtype(chunk[col]):
                                fields.append(_format_int_column(chunk[col]))
                            else:
                                fields.append(_format_generic_column(chunk[col]))

                        fh.write(_rows_to_bytes(fields, eol_b))

                        # Yield the GIL between chunks so the CLI spinner stays smooth
                        time.sleep(0)

                logger.info(f"Saved IMU CSV: {new_filename}")
                return True

            except Exception as e:
                logger.error(
                    f"Failed to save CSV {output_path if output_path else 'Unknown'}: {e}"
                )
                return False

    def save_aud_wav(self, audio_data, meta):
        """
        Saves the Audio_data to .WAV with a timestamped filename.
        """
        if audio_data is not None and len(audio_data) > 0:
            output_path = None
            try:
                duration_seconds = len(audio_data) / meta["SampleRate"]
                start_dt = meta["Start_Time"]
                end_dt = start_dt + timedelta(seconds=duration_seconds)

                time_fmt = "%Y%m%d_%H%M%S"
                start_string = start_dt.strftime(time_fmt)
                end_string = end_dt.strftime(time_fmt)

                new_filename = f"{start_string}-{end_string}_{meta['DeviceID']}.wav"
                output_path = os.path.join(self.structure["aud"], new_filename)

                wavfile.write(output_path, meta["SampleRate"], audio_data)

                logger.debug(f"Saved Audio: {new_filename}")
                return True

            except Exception as e:
                logger.error(
                    f"Failed to save .WAV {output_path if output_path else 'Unknown'}: {e}"
                )
                return False
        else:
            return False

    def finalize_gps_csv(self, decoded_folder, session_id):
            """
            Locates the decoded GPS CSV ('Track-sdr.csv' from the native SDR solver
            or 'Track-geoTag.csv' from legacy GeoTag.exe), renames it using the
            Start-End timestamps found inside, and copies it to 'data/processed/gps/'.
            """
            sdr_csv = os.path.join(decoded_folder, "Track-sdr.csv")
            geotag_csv = os.path.join(decoded_folder, "Track-geoTag.csv")

            if os.path.exists(sdr_csv):
                source_csv = sdr_csv
            elif os.path.exists(geotag_csv):
                source_csv = geotag_csv
            else:
                logger.warning(f"Decoded GPS CSV not found in: {decoded_folder}")
                return False, 0

            try:
                df = pd.read_csv(source_csv)

                if df.empty:
                    logger.warning(f"GPS CSV is empty: {source_csv}")
                    return False, 0

                try:
                    start_str = f"{df.iloc[0]['Date']} {df.iloc[0]['UTC']}"
                    end_str = f"{df.iloc[-1]['Date']} {df.iloc[-1]['UTC']}"

                    start_dt = pd.to_datetime(start_str)
                    end_dt = pd.to_datetime(end_str)

                    fmt = "%Y%m%d-%H%M%S"
                    start_fmt = start_dt.strftime(fmt)
                    end_fmt = end_dt.strftime(fmt)

                except Exception as e:
                    logger.warning(
                        f"Could not parse dates from GPS CSV ({e}). Using generic name."
                    )
                    start_fmt = "UnknownStart"
                    end_fmt = "UnknownEnd"

                new_filename = f"{start_fmt}_{end_fmt}_{session_id}.csv"
                dest_path = os.path.join(self.structure["gps"], new_filename)

                shutil.copy2(source_csv, dest_path)

                logger.info(f"Finalized GPS CSV: {new_filename}")
                return True, len(df)

            except Exception as e:
                logger.error(f"Failed to finalize GPS CSV for {session_id}: {e}")
                return False, 0
