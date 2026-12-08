#!/usr/bin/env python
"""
Generic two-image registration with PALOM.

Aligns a *moving* image onto a *reference* image using ONE channel from each,
then warps ALL channels of the moving image into the reference space.

Works with any TIFF-based image tifffile can read: OME-TIFF (pyramidal or flat),
plain TIFF, RGB (e.g. H&E), multi-channel, Z-stacks (max-projected), SVS, NDPI ...

Channel rules
-------------
* Image with a single channel -> that channel is used, nothing to specify.
* Image with >1 channel       -> you MUST say which channel to use for alignment,
                                 either by 0-based index (e.g. 1) or by name
                                 (OME channel name such as "DAPI"; RGB images
                                 also accept "R", "G", "B").
  If you forget, the script stops and lists the available channels.

Usage
-----
Single pair:
    python palom_align.py pair \
        --ref_path dapi.ome.tif --moving_path he.svs \
        --moving_channel G --out_folder out --name sample1

Batch from a CSV:
    python palom_align.py batch --csv_table_path pairs.csv --out_folder out \
        --moving_channel G

    Required columns : Name, ref_image_path, moving_image_path
    Optional columns : ref_channel, moving_channel
                       (per-row value; an empty cell falls back to the CLI value)

Outputs (per pair, in out_folder)
---------------------------------
    <name>_reference.ome.tif          reference image, all channels, at `level`
    <name>_moving_registered.ome.tif  moving image, all channels, warped to the reference
    <name>_merged.ome.tif             (optional, --save_merged) both in one file
    <name>_palom_transform.npz        block affine matrices + parameters
    <name>_crop_<i>.png               (optional) QC crops: red = reference, green = moving
    <name>_qc_*.png                   (optional) whole-slide downsampled QC: ref, moving
                                      before/after, and red/green overlays before/after
    registration_summary.csv          (batch mode) status of every row

Resolution parameters
---------------------
    level     : registration/output resolution, downsample = 2**level from full res.
    thumbnail : resolution used for the coarse affine step, downsample = 2**thumbnail
                from full res (must be > level).
"""

import gc
import os
import random
import re
import traceback
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import dask.array as da
import fire
import numpy as np
import palom
import pandas as pd
import tifffile

CHUNK = 2048


# -----------------------------------------------------------------------------
# Reading
# -----------------------------------------------------------------------------

@dataclass
class LoadedImage:
    """One image at one resolution; `data` is always a (C, Y, X) dask array."""
    path: str
    data: da.Array
    channel_names: list
    pixel_size: float  # µm per pixel at this resolution, None if unknown

    @property
    def n_channels(self):
        return self.data.shape[0]


def _parse_ome(ome_xml):
    """Return (channel_names, physical_size_x_um) from OME-XML, None where absent."""
    if not ome_xml:
        return None, None
    try:
        root = ET.fromstring(ome_xml)
    except ET.ParseError:
        return None, None
    pixels = next((el for el in root.iter() if el.tag.split("}")[-1] == "Pixels"), None)
    if pixels is None:
        return None, None

    names = [ch.get("Name") for ch in pixels if ch.tag.split("}")[-1] == "Channel"]

    px = pixels.get("PhysicalSizeX")
    if px is not None:
        unit = pixels.get("PhysicalSizeXUnit", "µm")
        px = float(px) * {"nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}.get(unit, 1.0)
    return names or None, px


def _svs_mpp(tif):
    """Microns-per-pixel from an Aperio SVS description, if present."""
    desc = tif.pages[0].description or ""
    m = re.search(r"MPP\s*=\s*([\d.]+)", desc)
    return float(m.group(1)) if m else None


def _tiff_resolution_um(tif):
    """Microns-per-pixel from the XResolution/ResolutionUnit tags (e.g. NDPI)."""
    tags = tif.pages[0].tags
    if "XResolution" not in tags:
        return None
    num, den = tags["XResolution"].value
    if not num or not den:
        return None
    px_per_unit = num / den
    unit = int(tags["ResolutionUnit"].value) if "ResolutionUnit" in tags else 2
    if unit == 3:                       # centimetre
        return 1e4 / px_per_unit
    if unit == 2 and px_per_unit > 1000:  # inch; ignore default 72/96/300 dpi values
        return 25400 / px_per_unit
    return None


def _pick_pyramid_level(series, downsample):
    """
    Pick the stored pyramid level closest to (but not coarser than) `downsample`.
    Returns (level_index, extra_stride) so that level_downsample * stride == downsample.
    """
    base = series.levels[0]
    base_y = base.shape[base.axes.index("Y")]
    best_idx, best_ds = 0, 1
    for idx, lv in enumerate(series.levels):
        if "Y" not in lv.axes:
            continue
        ds = base_y / lv.shape[lv.axes.index("Y")]
        ds_int = int(round(ds))
        if (ds_int >= 1 and abs(ds - ds_int) < 0.02 * ds_int
                and downsample % ds_int == 0 and ds_int > best_ds):
            best_idx, best_ds = idx, ds_int
    return best_idx, downsample // best_ds


def _level_as_dask(path, series_index, level_index, series):
    """Lazily open one pyramid level as dask; fall back to loading into memory."""
    try:
        import zarr
        store = tifffile.imread(path, aszarr=True, series=series_index, level=level_index)
        return da.from_zarr(zarr.open(store, mode="r"))
    except Exception as err:  # noqa: BLE001 - any zarr/tifffile incompatibility
        print(f"[WARN] lazy reading failed ({err}); loading the level into memory")
        return da.from_array(series.levels[level_index].asarray())


def _to_cyx(arr, axes):
    """
    Bring an array with tifffile axes (e.g. 'TCZYX', 'YXS', 'IYX') to (C, Y, X).
    T and other extra axes -> first index; Z -> max projection;
    C and S (RGB samples) become channels; unlabelled stacks (I, Q) are treated
    as channels when there is no C/S axis.
    """
    axes = axes.upper()
    if "C" not in axes and "S" not in axes:
        for ax in axes:
            if ax not in "YXZT" and arr.shape[axes.index(ax)] > 1:
                print(f"[INFO] treating axis '{ax}' as channels")
                axes = axes.replace(ax, "C")
                break

    for ax in list(axes):
        if ax in "YXCS":
            continue
        i = axes.index(ax)
        if ax == "Z" and arr.shape[i] > 1:
            print(f"[INFO] max-projecting {arr.shape[i]} Z planes")
            arr = arr.max(axis=i)
        else:
            if arr.shape[i] > 1:
                print(f"[INFO] axis '{ax}' has {arr.shape[i]} entries, using the first")
            arr = arr[(slice(None),) * i + (0,)]
        axes = axes[:i] + axes[i + 1:]

    is_rgb = "S" in axes and arr.shape[axes.index("S")] in (3, 4)
    order = [axes.index(a) for a in ("C", "S") if a in axes]
    order += [axes.index("Y"), axes.index("X")]
    arr = arr.transpose(order)
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim == 4:  # both C and S present
        arr = arr.reshape((-1,) + arr.shape[-2:])
    return arr, is_rgb


def read_image(path, level=0, series_index=0):
    """Read `path` at downsample 2**level as a LoadedImage with (C, Y, X) data."""
    downsample = 2 ** level
    with tifffile.TiffFile(path) as tif:
        series = tif.series[series_index]
        lvl_idx, stride = _pick_pyramid_level(series, downsample)
        axes = series.levels[lvl_idx].axes
        ome_names, px = _parse_ome(tif.ome_metadata)
        if px is None:
            px = _svs_mpp(tif)
        if px is None:
            px = _tiff_resolution_um(tif)
        if px is not None:
            print(f"[INFO] full-resolution pixel size: {px:.4f} µm")
        arr = _level_as_dask(path, series_index, lvl_idx, series)

    print(f"[INFO] {os.path.basename(path)}: axes={axes} shape={arr.shape} "
          f"(stored level {lvl_idx}, extra stride {stride})")
    arr, is_rgb = _to_cyx(arr, axes)
    if stride > 1:
        arr = arr[:, ::stride, ::stride]
    arr = arr.rechunk((1, CHUNK, CHUNK))

    n = arr.shape[0]
    if ome_names and len(ome_names) == n:
        names = [nm or f"C{i}" for i, nm in enumerate(ome_names)]
    elif is_rgb:
        names = ["R", "G", "B", "A"][:n]
    else:
        names = [f"C{i}" for i in range(n)]

    return LoadedImage(path=path, data=arr, channel_names=names,
                       pixel_size=px * downsample if px else None)


# -----------------------------------------------------------------------------
# Channel selection
# -----------------------------------------------------------------------------

def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def resolve_channel(img, spec, role):
    """Turn a user channel spec (None / index / name) into a channel index."""
    n = img.n_channels
    listing = ", ".join(f"{i}={nm}" for i, nm in enumerate(img.channel_names))

    if _is_missing(spec):
        if n == 1:
            return 0
        raise ValueError(
            f"{role} image '{img.path}' has {n} channels [{listing}]. "
            f"Choose the one to align with --{role}_channel (index or name)."
        )

    if isinstance(spec, (int, np.integer)) or str(spec).strip().isdigit():
        idx = int(spec)
        if not 0 <= idx < n:
            raise ValueError(f"{role}_channel={idx} is out of range for "
                             f"'{img.path}' with {n} channel(s) [{listing}]")
        return idx

    wanted = str(spec).strip().lower()
    matches = [i for i, nm in enumerate(img.channel_names) if nm.lower() == wanted]
    if len(matches) == 1:
        return matches[0]
    problem = "is ambiguous" if matches else "was not found"
    raise ValueError(f"{role}_channel='{spec}' {problem} in '{img.path}' [{listing}]")


# -----------------------------------------------------------------------------
# Writing
# -----------------------------------------------------------------------------

def _write_ome(arr, path, pixel_size, channel_names, tile=1024, downscale=2,
               min_size=512, compression="zlib"):
    """
    Write a (C, Y, X) dask array as a tiled, pyramidal OME-TIFF.

    Each pyramid level is first computed once into a temporary zarr store next to
    the output (so the expensive base level, e.g. the warp, is computed only once
    and nothing is read back from the half-written TIFF), then streamed tile by
    tile into the TIFF. The temporary store is deleted afterwards.
    """
    import shutil
    import tempfile
    import zarr

    out_dir = os.path.dirname(os.path.abspath(path))
    tmp = tempfile.mkdtemp(prefix=".pyramid_tmp_", dir=out_dir)
    try:
        levels = []
        cur = arr.rechunk((1, tile, tile))
        while True:
            store = os.path.join(tmp, f"level{len(levels)}.zarr")
            da.to_zarr(cur, store, overwrite=True)
            levels.append(zarr.open(store, mode="r"))
            h, w = levels[-1].shape[1:]
            if min(h, w) // downscale < min_size:
                break
            cur = da.from_zarr(store)[:, ::downscale, ::downscale].rechunk((1, tile, tile))
        print(f"[INFO] writing {path}: {len(levels)} levels, base {levels[0].shape}")

        def tiles(z):
            c_n, h, w = z.shape
            for c in range(c_n):
                for y in range(0, h, tile):
                    for x in range(0, w, tile):
                        t = np.asarray(z[c, y:y + tile, x:x + tile])
                        if t.shape != (tile, tile):  # pad edge tiles
                            t = np.pad(t, ((0, tile - t.shape[0]), (0, tile - t.shape[1])))
                        yield t

        metadata = {
            "axes": "CYX",
            "Channel": {"Name": list(channel_names)},
            "PhysicalSizeX": pixel_size, "PhysicalSizeXUnit": "µm",
            "PhysicalSizeY": pixel_size, "PhysicalSizeYUnit": "µm",
        }
        opts = dict(tile=(tile, tile), photometric="minisblack", compression=compression)
        with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tw:
            base = levels[0]
            tw.write(tiles(base), shape=base.shape, dtype=base.dtype,
                     subifds=len(levels) - 1, metadata=metadata, **opts)
            for z in levels[1:]:
                tw.write(tiles(z), shape=z.shape, dtype=z.dtype,
                         subfiletype=1, metadata=None, **opts)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def save_palom_transform(aligner, out_folder, name, level, thumbnail, ref_ch, moving_ch):
    mxs = aligner.block_affine_matrices_da
    if hasattr(mxs, "compute"):
        mxs = mxs.compute()
    out_path = os.path.join(out_folder, f"{name}_palom_transform.npz")
    extra = {}
    coarse = getattr(aligner, "coarse_affine_matrix", None)
    if coarse is not None:
        extra["coarse_affine_matrix"] = np.asarray(coarse)
    np.savez_compressed(
        out_path,
        **extra,
        block_affine_matrices=mxs,
        level=level,
        thumbnail=thumbnail,
        scale=2 ** level,
        ref_shape=np.array(aligner.ref_img.shape),
        moving_shape=np.array(aligner.moving_img.shape),
        ref_channel=ref_ch,
        moving_channel=moving_ch,
    )
    print(f"[INFO] saved transform -> {out_path}")
    return out_path


def _to_uint8(img):
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, (1, 99.5))
    if hi <= lo:
        return np.zeros(img.shape, np.uint8)
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _save_png(img, path_no_ext):
    """Save a uint8 (Y, X) or (Y, X, 3) image as PNG (TIFF if scikit-image is missing)."""
    try:
        from skimage.io import imsave
        imsave(path_no_ext + ".png", img, check_contrast=False)
    except ImportError:
        tifffile.imwrite(path_no_ext + ".tif", img,
                         photometric="rgb" if img.ndim == 3 else "minisblack")


def _overlay(red, green):
    """Red/green overlay of two 2D images; `green` is cropped/padded to red's shape."""
    h, w = red.shape
    g = np.zeros((h, w), green.dtype)
    gh, gw = min(h, green.shape[0]), min(w, green.shape[1])
    g[:gh, :gw] = green[:gh, :gw]
    return np.dstack([_to_uint8(red), _to_uint8(g), np.zeros((h, w), np.uint8)])


def save_random_crops(ref_ch, warped_ch, out_folder, name, n_crops, crop_size, seed=0):
    """QC overlays: red = reference channel, green = registered moving channel."""
    h, w = ref_ch.shape
    cs = min(crop_size, h, w)
    rng = random.Random(seed)
    for i in range(n_crops):
        y, x = rng.randint(0, h - cs), rng.randint(0, w - cs)
        r = np.asarray(ref_ch[y:y + cs, x:x + cs])
        g = np.asarray(warped_ch[y:y + cs, x:x + cs])
        _save_png(_overlay(r, g), os.path.join(out_folder, f"{name}_crop_{i}"))


def save_qc_thumbnails(ref_path, moving_path, registered_path, ri, mi,
                       out_folder, name, qc_level, level, qc_invert_moving=False):
    """
    Whole-slide downsampled QC images (downsample 2**qc_level from full res):
      <name>_qc_ref.png                  reference alignment channel
      <name>_qc_moving_raw.png           moving alignment channel, before registration
      <name>_qc_moving_registered.png    moving alignment channel, after registration
      <name>_qc_overlay_before.png       red = ref, green = moving before registration
      <name>_qc_overlay_after.png        red = ref, green = moving after registration
    The registered image is read back from the written pyramid, so this is cheap.
    """
    ref_t = read_image(ref_path, qc_level).data[ri].compute()
    raw_t = read_image(moving_path, qc_level).data[mi].compute()
    # the registered file is already at 2**level, so read it relative to that
    reg_t = read_image(registered_path, qc_level - level).data[mi].compute()

    def prep(img):  # optional inversion, e.g. bright-background H&E vs dark DAPI
        img = _to_uint8(img)
        return 255 - img if qc_invert_moving else img

    raw_t, reg_t = prep(raw_t), prep(reg_t)
    base = os.path.join(out_folder, f"{name}_qc_")
    _save_png(_to_uint8(ref_t), base + "ref")
    _save_png(raw_t, base + "moving_raw")
    _save_png(reg_t, base + "moving_registered")
    _save_png(_overlay(ref_t, raw_t), base + "overlay_before")
    _save_png(_overlay(ref_t, reg_t), base + "overlay_after")
    print(f"[INFO] saved QC thumbnails -> {base}*.png")


# -----------------------------------------------------------------------------
# Registration
# -----------------------------------------------------------------------------

def register_pair(
    ref_path,
    moving_path,
    out_folder,
    name=None,
    ref_channel=None,
    moving_channel=None,
    level=0,
    thumbnail=5,
    n_keypoints=4000,
    block_size=4096,
    block_step=2048,
    pixel_size=None,
    save_merged=False,
    save_crops=True,
    n_crops=10,
    crop_size=2000,
    save_qc_thumbs=True,
    qc_level=None,
    qc_invert_moving=False,
):
    """
    Register `moving_path` onto `ref_path`.

    ref_channel / moving_channel : channel used for alignment (index or name).
        Only required when that image has more than one channel.
    pixel_size : full-resolution pixel size in µm, overrides the file metadata.
    n_crops / crop_size : number of random QC crops and their side length in
        full-resolution (level 0) pixels, independent of `level`.
    save_qc_thumbs : save whole-slide downsampled before/after overlays.
    qc_level : downsample 2**qc_level from full res for those (default: thumbnail).
    qc_invert_moving : invert the moving channel in QC images (e.g. H&E vs DAPI).
    """
    if thumbnail <= level:
        raise ValueError(f"thumbnail ({thumbnail}) must be larger than level ({level})")
    name = str(name or os.path.splitext(os.path.basename(moving_path))[0]).replace("/", "_")
    os.makedirs(out_folder, exist_ok=True)

    print(f"[INFO] === {name} ===")
    ref = read_image(ref_path, level)
    mov = read_image(moving_path, level)

    ri = resolve_channel(ref, ref_channel, "ref")
    mi = resolve_channel(mov, moving_channel, "moving")
    print(f"[INFO] aligning ref channel {ri} ({ref.channel_names[ri]}) with "
          f"moving channel {mi} ({mov.channel_names[mi]})")

    ref_ch = ref.data[ri]
    mov_ch = mov.data[mi]

    # Thumbnails are small: load once into memory instead of re-reading the image.
    t = 2 ** (thumbnail - level)
    ref_thumb = da.from_array(ref_ch[::t, ::t].compute())
    mov_thumb = da.from_array(mov_ch[::t, ::t].compute())

    aligner = palom.align.Aligner(
        ref_img=ref_ch,
        moving_img=mov_ch,
        ref_thumbnail=ref_thumb,
        moving_thumbnail=mov_thumb,
        ref_thumbnail_down_factor=t,
        moving_thumbnail_down_factor=t,
    )
    print("[INFO] coarse affine registration")
    aligner.coarse_register_affine(n_keypoints=n_keypoints)
    gc.collect()

    print("[INFO] block-wise refinement")
    aligner.block_size = block_size  # large blocks = faster; fine if local warping is small
    aligner.block_step = block_step
    aligner.compute_shifts()
    try:
        aligner.constrain_shifts()
    except ValueError as err:
        # Happens when (almost) all block shifts are identical, e.g. at a very
        # coarse `level`: there are no outliers to remove, so keep them all.
        print(f"[WARN] could not filter outlier block shifts ({err}); "
              f"keeping all shifts. Consider a finer --level.")
    save_palom_transform(aligner, out_folder, name, level, thumbnail, ri, mi)

    # Warp every channel of the moving image into reference space.
    warped = palom.align.block_affine_transformed_moving_img(
        ref_img=ref_ch,
        moving_img=mov.data,
        mxs=aligner.block_affine_matrices_da,
    )
    if warped.ndim == 2:
        warped = warped[None]

    if pixel_size is not None:
        px = float(pixel_size) * 2 ** level
    elif ref.pixel_size is not None:
        px = ref.pixel_size
    else:
        print("[WARN] no pixel size in reference metadata; writing pixel_size=1 "
              "(pass --pixel_size to set it)")
        px = 1.0

    print("[INFO] writing images")
    registered_path = os.path.join(out_folder, f"{name}_moving_registered.ome.tif")
    _write_ome(ref.data, os.path.join(out_folder, f"{name}_reference.ome.tif"),
               px, ref.channel_names)
    _write_ome(warped, registered_path, px, mov.channel_names)
    if save_merged:
        dtype = np.result_type(ref.data.dtype, warped.dtype)
        merged = da.concatenate([ref.data.astype(dtype), warped.astype(dtype)], axis=0)
        names = [f"ref_{n}" for n in ref.channel_names] + \
                [f"moving_{n}" for n in mov.channel_names]
        _write_ome(merged, os.path.join(out_folder, f"{name}_merged.ome.tif"), px, names)

    if save_crops:
        # crop_size is given in full-resolution (level 0) pixels; convert to `level`
        crop_px = max(1, int(round(crop_size / 2 ** level)))
        print(f"[INFO] writing {n_crops} QC crops of {crop_size} px at full res "
              f"({crop_px} px at level {level})")
        save_random_crops(ref_ch, warped[mi], out_folder, name, n_crops, crop_px)

    if save_qc_thumbs:
        qc = thumbnail if qc_level is None else qc_level
        if qc < level:
            raise ValueError(f"qc_level ({qc}) must be >= level ({level})")
        save_qc_thumbnails(ref_path, moving_path, registered_path, ri, mi,
                           out_folder, name, qc, level, qc_invert_moving)

    print(f"[INFO] done: {name}")


def batch(
    csv_table_path,
    out_folder,
    ref_channel=None,
    moving_channel=None,
    level=0,
    thumbnail=5,
    n_keypoints=4000,
    block_size=4096,
    block_step=2048,
    pixel_size=None,
    save_merged=False,
    save_crops=True,
    n_crops=10,
    crop_size=2000,
    save_qc_thumbs=True,
    qc_level=None,
    qc_invert_moving=False,
):
    """
    Register every row of a CSV with columns Name, ref_image_path, moving_image_path
    and optional ref_channel, moving_channel (empty cell -> the CLI value).
    A failing row is reported and skipped; see registration_summary.csv.
    """
    table = pd.read_csv(csv_table_path, dtype=str, keep_default_na=False)
    missing = {"Name", "ref_image_path", "moving_image_path"} - set(table.columns)
    if missing:
        raise ValueError(f"CSV is missing column(s): {sorted(missing)}")
    os.makedirs(out_folder, exist_ok=True)

    results = []
    for _, row in table.iterrows():
        rc = row.get("ref_channel", "")
        mc = row.get("moving_channel", "")
        try:
            register_pair(
                ref_path=row["ref_image_path"],
                moving_path=row["moving_image_path"],
                out_folder=out_folder,
                name=row["Name"],
                ref_channel=ref_channel if _is_missing(rc) else rc,
                moving_channel=moving_channel if _is_missing(mc) else mc,
                level=level,
                thumbnail=thumbnail,
                n_keypoints=n_keypoints,
                block_size=block_size,
                block_step=block_step,
                pixel_size=pixel_size,
                save_merged=save_merged,
                save_crops=save_crops,
                n_crops=n_crops,
                crop_size=crop_size,
                save_qc_thumbs=save_qc_thumbs,
                qc_level=qc_level,
                qc_invert_moving=qc_invert_moving,
            )
            results.append({"Name": row["Name"], "status": "ok", "error": ""})
        except Exception as err:  # noqa: BLE001 - keep going with the other rows
            traceback.print_exc()
            print(f"[ERROR] {row['Name']} failed: {err}")
            results.append({"Name": row["Name"], "status": "failed", "error": str(err)})
        gc.collect()

    summary = pd.DataFrame(results)
    summary.to_csv(os.path.join(out_folder, "registration_summary.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    fire.Fire({"pair": register_pair, "batch": batch})
