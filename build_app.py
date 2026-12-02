import os
import platform
import shutil
import stat
import sys

import PyInstaller.__main__

from src.core.constants import BINARY_NAME_BASE, BUILD_TYPE, VERSION


# --- HELPERS ---
def remove_readonly(func, path, _):
    """
    Error handler for shutil.rmtree.
    If a file is read-only (common on Windows builds), this clears the
    read-only attribute and retries the deletion.
    """
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception as e:
        print(f"Warning: Could not delete {path}: {e}")


# --- VERSION CONFIGURATION ---
APP_NAME = f"{BINARY_NAME_BASE}_v{VERSION}"
FOLDER_NAME = f"{BINARY_NAME_BASE}_{BUILD_TYPE}" if BUILD_TYPE else APP_NAME

# 1. Clean previous builds
print(">>> Cleaning up previous build artifacts...")
if os.path.exists("dist"):
    shutil.rmtree("dist", onexc=remove_readonly)

if os.path.exists("build"):
    shutil.rmtree("build", onexc=remove_readonly)

# 2. Determine OS-specific settings
current_os = platform.system()
path_separator = os.pathsep  # ';' on Windows, ':' on Linux/Mac

if current_os == "Windows":
    binary_name = f"{APP_NAME}.exe"
else:
    binary_name = APP_NAME

# 3. Define PyInstaller Arguments
entry_point = "src/main.py"
args = [
    entry_point,
    f"--name={APP_NAME}",
    "--onefile",
    "--console",
    f"--add-data=config.yaml{path_separator}.",
    "--hidden-import=pandas",
    "--hidden-import=numpy",
    "--hidden-import=scipy.optimize",
    "--hidden-import=scipy.stats",
    "--hidden-import=scipy.special",
    "--hidden-import=scipy.fft",
    "--hidden-import=scipy.spatial.transform._rotation_groups",
    "--hidden-import=questionary",
    "--hidden-import=prompt_toolkit",
    "--hidden-import=certifi",
    "--collect-data=certifi",  # ship cacert.pem so HTTPS verification works in the frozen exe
    "--clean",
    "--noconfirm",
]

print(f">>> Building {APP_NAME} on {current_os}...")
PyInstaller.__main__.run(args)

# --- POST-BUILD ORGANIZATION ---
print(f"\n>>> Organizing Output into '{FOLDER_NAME}'...")

dist_root = "dist"
final_folder_path = os.path.join(dist_root, FOLDER_NAME)

# Handle Linux/macOS binary-vs-folder name collision
binary_collision_path = None
if os.path.isfile(final_folder_path):
    binary_collision_path = final_folder_path + ".tmp_binary"
    if os.path.exists(binary_collision_path):
        os.remove(binary_collision_path)
    os.rename(final_folder_path, binary_collision_path)

# A. Create the Root Folder Structure (Matching config.yaml paths)
os.makedirs(final_folder_path, exist_ok=True)
os.makedirs(os.path.join(final_folder_path, "logs"), exist_ok=True)
os.makedirs(os.path.join(final_folder_path, "data", "raw"), exist_ok=True)
os.makedirs(os.path.join(final_folder_path, "data", "processed"), exist_ok=True)
os.makedirs(os.path.join(final_folder_path, "data", "ephemeris"), exist_ok=True)

# B. Move the Executable
src_exe = os.path.join(dist_root, binary_name)
dst_exe = os.path.join(final_folder_path, binary_name)

if binary_collision_path is not None:
    os.rename(binary_collision_path, dst_exe)
    print(f"[Move] Moved binary to {dst_exe}")
elif os.path.exists(src_exe):
    shutil.move(src_exe, dst_exe)
    print(f"[Move] Moved binary to {dst_exe}")
else:
    print(f"[Error] Could not find build artifact: {src_exe}")

# C. Copy Config & Optional Custom Regions
if os.path.exists("config.yaml"):
    shutil.copy("config.yaml", os.path.join(final_folder_path, "config.yaml"))

if os.path.exists(os.path.join("data", "regions.json")):
    shutil.copy(
        os.path.join("data", "regions.json"),
        os.path.join(final_folder_path, "data", "regions.json"),
    )

# D. Copy External Tools if they exist (Optional legacy fallback)
src_tools = "external_tools"
dst_tools = os.path.join(final_folder_path, "external_tools")

if os.path.exists(src_tools):
    shutil.copytree(src_tools, dst_tools, dirs_exist_ok=True)
    print(f"[OK] Copied external tools to {dst_tools}")
else:
    print(
        "[Info] 'external_tools' folder not found. Using Native Python SDR Solver (default)."
    )

# E. Write the User Manual (README.txt)
readme_path = os.path.join(final_folder_path, "README.txt")
with open(readme_path, "w", encoding="utf-8") as f:
    f.write(f"VesperFlow v{VERSION}\n")
    f.write("===============================================================\n")
    f.write("A cross-platform tool for decoding IMU, Audio, and GPS data from Vesper Tags.\n\n")

    f.write("[ QUICK START ]\n")
    f.write("1. Copy your raw session folders into 'data/raw/' (or the path in config.yaml).\n")
    f.write("   The tool scans recursively, so subfolders inside session folders\n")
    f.write("   are handled automatically. Example structure:\n")
    f.write("     data/raw/\n")
    f.write("       20250929_tag1/\n")
    f.write("         imu/  -> 0M.BIN, 1M.BIN, ...\n")
    f.write("         aud/  -> 0U.BIN, 1U.BIN, ...\n")
    f.write("         gps/  -> 0G.BIN, 1G.BIN, ...\n\n")
    f.write("2. Run the VesperFlow executable.\n")
    f.write("3. Use the Interactive Pre-Flight Menu to verify paths, select your GPS\n")
    f.write("   deployment region, customize the report, or toggle Quick Test limits.\n")
    f.write("   (Tip: Pass '--headless' or set 'interactive_menu: false' in config.yaml\n")
    f.write("   to skip the menu on headless servers or batch jobs).\n")
    f.write("4. Select 'Start Processing Pipeline' and find your results in 'data/processed/'.\n\n")

    f.write("[ OUTPUTS ]\n")
    f.write("- IMU:    Converted to .CSV with precise per-packet timestamps, NaN glitch\n")
    f.write("          masking, and optional Temperature (C) / Barometric Pressure (hPa).\n")
    f.write("- AUD:    Converted to .WAV (48kHz, 64KB page-boundary artifacts removed).\n")
    f.write("- GPS:    Converted to .DAT snapshots, solved to .CSV coordinates, and logged\n")
    f.write("          with per-snapshot diagnostics (Track-sdr-diagnostics.csv).\n")
    f.write("- REPORT: Saved to 'data/processed/report_cards/' (supports compact, verbose,\n")
    f.write("          and custom component modes).\n\n")

    f.write("[ GPS DECODING — NATIVE SDR SOLVER ]\n")
    f.write("VesperFlow includes a built-in, cross-platform GPS SDR Solver (gps_solver: 'sdr').\n")
    f.write("- Internet Connection: On the first run for a new deployment date, VesperFlow\n")
    f.write("  automatically downloads and caches daily NASA/IGS broadcast satellite orbits\n")
    f.write("  into 'data/ephemeris/'. Subsequent runs work completely offline.\n")
    f.write("- Deployment Region: Set 'gps_region' in the startup menu or config.yaml\n")
    f.write("  (e.g., 'europe', 'germany', 'madagascar', 'affenwald'), or add custom study\n")
    f.write("  bounding boxes via the menu (saved to 'data/regions.json').\n")
    f.write("- Legacy GeoTag Mode: To use the legacy Windows GeoTag.exe instead, set\n")
    f.write("  gps_solver: 'geotag' and place GeoTag.exe inside external_tools/CG/.\n\n")

    f.write("[ TROUBLESHOOTING ]\n")
    f.write("- If the window closes immediately, check the 'logs' folder.\n")
    f.write(
        "- If you see 'Windows protected your PC', click 'More Info' -> 'Run Anyway'.\n"
    )
    f.write("- GPS not decoding on a new dataset? Ensure you have an active internet\n")
    f.write("  connection on the first run so RINEX ephemeris files can download.\n\n")

    f.write("[ HOW TO PROCESS THE NEXT BATCH ] (Session 2, 3, etc.)\n")
    f.write("* CLEAN UP FIRST:\n")
    f.write(
        "  Before starting a new batch, move your old raw files out of 'data/raw/'\n"
    )
    f.write(
        "  and move your results out of 'data/processed/' to permanent storage.\n\n"
    )
    f.write("  [WHY?] The tool processes EVERYTHING inside the input folder. If you\n")
    f.write("  leave old files there, it will re-scan and re-process them.\n\n")

    f.write("===============================================================\n")
    f.write("LEGAL NOTICE:\n")
    f.write(
        "This software is an independent research tool. It is NOT affiliated with,\n"
    )
    f.write("authorized, or endorsed by A.S.D. (Alexander Schwartz Developments).\n")
    f.write("Vesper is a registered trademark of A.S.D.\n")

print("\n[OK] Build Complete!")
if current_os == "Windows":
    print(f"Go to the 'dist' folder and ZIP the '{FOLDER_NAME}' folder.")
else:
    print(
        f"⚠️  NOTE: You built this on {current_os}. The binary '{binary_name}' will NOT run on Windows OS."
    )
