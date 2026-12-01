import os
import re
import struct
import logging
from collections import Counter

logger = logging.getLogger("vesperflow")

_CHUNK_DIR_RE = re.compile(r"^(?:\d{1,3}|chunk[_-]?\d+|part[_-]?\d+)$", re.IGNORECASE)
_SENSOR_DIR_NAMES = {
    "imu", "imu10", "motion", "acc",
    "aud", "audio", "mic", "sound",
    "gps", "gnss", "aclys",
}
_FILE_HEADER_MAGIC = 0xDEAFDAC0


def _is_chunk_dir(name: str) -> bool:
    return bool(_CHUNK_DIR_RE.match(name))


def _is_sensor_dir(name: str) -> bool:
    return name.strip().lower() in _SENSOR_DIR_NAMES


def _peek_device_id(filepath: str) -> str | None:
    """Reads bytes 0..7 of a 128-byte IMU/Audio header to extract its hex DeviceID."""
    try:
        with open(filepath, "rb") as f:
            hdr = f.read(8)
        if len(hdr) == 8 and struct.unpack("<I", hdr[0:4])[0] == _FILE_HEADER_MAGIC:
            return f"{struct.unpack('<I', hdr[4:8])[0]:X}"
    except OSError:
        pass
    return None


def _build_session_names(session_roots: list[str], root_abs: str) -> dict[str, str]:
    """
    Maps each resolved session directory path to a clean, collision-free session name.
    Uses the folder basename when unique; prepends distinguishing parent folders if
    two nested tags share the same folder name (e.g., Week1/tag1 vs Week2/tag1).
    """
    base_names = {}
    for s_root in session_roots:
        if s_root == root_abs:
            base_names[s_root] = os.path.basename(root_abs) or "root"
        else:
            base_names[s_root] = os.path.basename(s_root)

    counts = Counter(base_names.values())
    resolved = {}

    for s_root in session_roots:
        base = base_names[s_root]
        if counts[base] == 1:
            resolved[s_root] = base
            continue

        # Disambiguate colliding basenames using relative path segments
        siblings = [p for p in session_roots if base_names[p] == base and p != root_abs]
        rel_parts = [os.path.relpath(p, root_abs).split(os.sep) for p in siblings]

        # Strip any common wrapper prefix shared by the colliding paths
        common_len = 0
        if len(rel_parts) > 1:
            min_len = min(len(parts) for parts in rel_parts) - 1
            while common_len < min_len and len({parts[common_len] for parts in rel_parts}) == 1:
                common_len += 1

        if s_root == root_abs:
            resolved[s_root] = base
        else:
            parts = os.path.relpath(s_root, root_abs).split(os.sep)[common_len:]
            resolved[s_root] = "_".join(parts)

    return resolved


def _check_session_collisions(session_name: str, files_map: dict) -> None:
    """
    Zero-cost safety guard: checks if any sensor in a session contains duplicate
    sequence filenames (e.g., two 0M.BIN files), indicating mixed tags.
    Only touches disk to read 8-byte headers if a collision is actually found.
    """
    for sensor_key in ("imu", "aud", "gps"):
        paths = files_map[sensor_key]
        if len(paths) < 2:
            continue

        by_name: dict[str, list[str]] = {}
        for p in paths:
            by_name.setdefault(os.path.basename(p).upper(), []).append(p)

        dupes = {name: p_list for name, p_list in by_name.items() if len(p_list) > 1}
        if not dupes:
            continue

        sample_names = ", ".join(sorted(dupes.keys())[:3])
        extra = f" (+{len(dupes) - 3} more)" if len(dupes) > 3 else ""

        device_ids = set()
        if sensor_key in ("imu", "aud"):
            for p_list in dupes.values():
                for p in p_list:
                    dev_id = _peek_device_id(p)
                    if dev_id:
                        device_ids.add(dev_id)

        if len(device_ids) > 1:
            logger.warning(
                f"[COLLISION] Session '{session_name}' mixes multiple hardware tags "
                f"(DeviceIDs: {', '.join(sorted(device_ids))}) with duplicate {sensor_key.upper()} "
                f"files ({sample_names}{extra}). Place each tag in its own subfolder to avoid merged outputs."
            )
        else:
            logger.warning(
                f"[COLLISION] Session '{session_name}' contains duplicate {sensor_key.upper()} "
                f"sequence files ({sample_names}{extra}). Verify that separate tags were not placed in the same folder."
            )


def scan_raw_files(root_folder):
    """
    Recursively scans root_folder to find all Vesper .BIN files and groups them
    bottom-up by true Tag/Session root—handling extra wrapper folders, deep nesting,
    chunk subfolders (0, 1, chunk_00), and single-tag root drops automatically.

    Returns:
        dict: {
            "20250929_vesper1": {"gps": [], "aud": [], "imu": []},
            "20250929_vesper2": {"gps": [], "aud": [], "imu": []},
            ...
        }
    """
    logger.info(f"Scanning for files in: {root_folder}")

    if not os.path.exists(root_folder):
        logger.error(f"Raw data folder not found: {root_folder}")
        return {}

    root_abs = os.path.abspath(root_folder)

    # 1. Single-pass recursive walk to collect .BIN files per leaf directory
    dir_files: dict[str, dict[str, list[str]]] = {}
    dir_sensors: dict[str, set[str]] = {}
    total_files = 0

    try:
        for dirpath, dirnames, filenames in os.walk(root_abs):
            # Prune hidden directories (.git, .Trash) and macOS zip artifacts (__MACOSX)
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d != "__MACOSX"
            )

            bucket = {"gps": [], "aud": [], "imu": []}
            sensors_here = set()

            for filename in sorted(filenames):
                if filename.startswith("."):
                    continue

                name_upper = filename.upper()
                if not name_upper.endswith(".BIN"):
                    continue

                full_path = os.path.join(dirpath, filename)
                if name_upper.endswith("G.BIN"):
                    bucket["gps"].append(full_path)
                    sensors_here.add("gps")
                elif name_upper.endswith("U.BIN"):
                    bucket["aud"].append(full_path)
                    sensors_here.add("aud")
                elif name_upper.endswith("M.BIN"):
                    bucket["imu"].append(full_path)
                    sensors_here.add("imu")
                else:
                    logger.warning(f"WARNING: SENSOR TYPE NOT FOUND FOR {filename}")

                total_files += 1

            if sensors_here:
                dir_files[dirpath] = bucket
                # Propagate sensor presence up to root_abs so sensor-folder checks know their subtree
                anc = dirpath
                while True:
                    dir_sensors.setdefault(anc, set()).update(sensors_here)
                    if anc == root_abs:
                        break
                    parent = os.path.dirname(anc)
                    if parent == anc:
                        break
                    anc = parent
    except Exception as e:
        logger.error(f"Error reading directory structure: {e}")
        return {}

    if not dir_files:
        logger.info("=" * 72)
        logger.info("Scan complete. Found 0 files across 0 tags.")
        logger.info("=" * 72)
        return {}

    # 2. Detect parent folders whose chunk-like children have overlapping .BIN filenames
    #    (e.g., raw/1/0M.BIN and raw/2/0M.BIN are distinct numeric tags, not chunks)
    chunk_children_by_parent: dict[str, list[str]] = {}
    for dpath in dir_files:
        if dpath != root_abs and _is_chunk_dir(os.path.basename(dpath)):
            chunk_children_by_parent.setdefault(os.path.dirname(dpath), []).append(dpath)

    overlapping_chunk_parents: set[str] = set()
    for parent, children in chunk_children_by_parent.items():
        if len(children) < 2:
            continue
        seen_names: set[str] = set()
        has_overlap = False
        for child in children:
            child_names = {
                os.path.basename(p).upper()
                for flist in dir_files[child].values()
                for p in flist
            }
            if seen_names & child_names:
                has_overlap = True
                break
            seen_names.update(child_names)
        if has_overlap:
            overlapping_chunk_parents.add(parent)

    # 3. Bottom-up resolution: step past [chunk folder] -> [single-sensor folder] -> Tag Root
    sessions_by_root: dict[str, dict[str, list[str]]] = {}
    for dirpath, bucket in dir_files.items():
        curr = dirpath

        # Step 1: climb past numeric/chunk folder (unless siblings collide like tag '1' vs '2')
        if (
            curr != root_abs
            and _is_chunk_dir(os.path.basename(curr))
            and os.path.dirname(curr) not in overlapping_chunk_parents
        ):
            curr = os.path.dirname(curr)

        # Step 2: climb past single-sensor subfolder (e.g., imu/, aud/, gps/)
        if (
            curr != root_abs
            and _is_sensor_dir(os.path.basename(curr))
            and len(dir_sensors.get(curr, set())) == 1
        ):
            curr = os.path.dirname(curr)

        entry = sessions_by_root.setdefault(curr, {"gps": [], "aud": [], "imu": []})
        entry["gps"].extend(bucket["gps"])
        entry["aud"].extend(bucket["aud"])
        entry["imu"].extend(bucket["imu"])

    # 4. Assign clean, collision-free session names and run duplicate-sequence guard
    sorted_roots = sorted(sessions_by_root.keys())
    name_map = _build_session_names(sorted_roots, root_abs)

    sessions_map = {}
    for s_root in sorted_roots:
        session_name = name_map[s_root]
        s_counts = sessions_by_root[s_root]
        sessions_map[session_name] = s_counts

        rel_path = os.path.relpath(s_root, root_abs)
        if rel_path != "." and os.sep in rel_path:
            logger.info(f"Auto-detected nested tag folder '{rel_path}' -> Tag '{session_name}'")

        _check_session_collisions(session_name, s_counts)

        logger.info(
            f"Found Tag '{session_name}': {len(s_counts['gps'])} GPS, "
            f"{len(s_counts['aud'])} Audio, {len(s_counts['imu'])} IMU"
        )

    logger.info("=" * 72)
    logger.info(f"Scan complete. Found {total_files} files across {len(sessions_map)} tags.")
    logger.info("=" * 72)
    return sessions_map
