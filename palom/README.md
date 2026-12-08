# Overview
This folder contains code for image alignment with [palom](https://github.com/labsyspharm/palom):

| Script | Purpose |
| ------ | ------- |
| `palom_align.py` | **Generic** alignment of any two images (any number of channels, any TIFF-based format) |
| `palom_HE_DAPI.py` | Original H&E ↔ DAPI alignment |
| `warp_xenium_with_palom.py` | Warp Xenium cell centroids with a PALOM transform |

# Preparing
Install conda environment using yml file:

`conda env create -f environment.yml`

And activate it:

`conda activate palom`

`palom_align.py` additionally uses `fire`, `pandas`, `zarr`, `dask` and `scikit-image` (all palom dependencies or already used by the other scripts).

---

# Generic image alignment (`palom_align.py`)

Aligns a **moving** image onto a **reference** image using **one channel from each**, then warps **all channels** of the moving image into the reference space.

Works with any TIFF-based image readable by `tifffile`: OME-TIFF (pyramidal or flat), plain TIFF, RGB (e.g. H&E), multi-channel, Z-stacks (max-projected), SVS, NDPI, ...

## Channel rules
- Image with a **single channel** → that channel is used, nothing to specify.
- Image with **more than one channel** → you **must** choose the channel used for alignment, by 0-based index (e.g. `1`) or by name (OME channel name such as `DAPI`; RGB images also accept `R`, `G`, `B`).
  If you forget, the script stops and lists the available channels, e.g. `has 3 channels [0=R, 1=G, 2=B]`.

> Note: fluorescence NDPI files are often stored as RGB even when they contain a single stain (R = G = B). In this case any channel works, e.g. `--ref_channel 1 --moving_channel 1`.

## Single pair

```bash
python palom_align.py pair \
    --ref_path "path/to/sample-DAPI.ndpi" \
    --moving_path "path/to/sample-TRITC.ndpi" \
    --ref_channel 1 \
    --moving_channel 1 \
    --level 2 \
    --thumbnail 7 \
    --out_folder aligned \
    --name sample1
```

Quote paths and names containing spaces. There is no generic `--channel` argument; use `--ref_channel` / `--moving_channel`.

## Many pairs (batch)

Prepare a CSV, one row per pair:

| Column | Required | Description |
| ------ | -------- | ----------- |
| `Name` | yes | Sample name, prefix of all output files (must be unique) |
| `ref_image_path` | yes | Reference (fixed) image |
| `moving_image_path` | yes | Image warped onto the reference |
| `ref_channel` | no | Alignment channel of the reference (index or name) |
| `moving_channel` | no | Alignment channel of the moving image (index or name) |

Empty channel cells fall back to `--ref_channel` / `--moving_channel` given on the command line. Extra columns are ignored.

```csv
Name,ref_image_path,moving_image_path,ref_channel,moving_channel
sample1,/path/sample1-DAPI.ndpi,/path/sample1-TRITC.ndpi,1,1
sample2,/path/sample2-DAPI.ndpi,/path/sample2-TRITC.ndpi,,
```

Run:

```bash
python palom_align.py batch \
    --csv_table_path pairs.csv \
    --out_folder aligned \
    --level 2 --thumbnail 7 \
    --n_crops 5 --crop_size 15000
```

A failing row is reported and skipped; `registration_summary.csv` in the output folder lists the status (and error) of every row. All parameters below apply to every row.

To run pairs in parallel, run several `pair` commands at once (e.g. with `xargs -P` or GNU `parallel`), one per CSV row. Each job needs temporary disk space in the output folder of roughly the uncompressed image size at the chosen `level`.

## Parameters

### Resolution
 - **level** (*default = 0*) - resolution of the block-wise registration **and of the output images**, as downsample `2**level` from full resolution. `0` keeps the original spatial resolution. If the file contains a stored pyramid level with that downsample it is read directly. For whole-slide images `2`–`3` (~1–2 µm/pixel) is usually a good trade-off; very coarse levels (e.g. `5`) leave too little detail for the block-wise refinement.
 - **thumbnail** (*default = 5*) - resolution of the coarse (global affine) registration, as downsample `2**thumbnail` **from full resolution**. Must be larger than `level`. Aim for the whole tissue being ~1–3k pixels across (5–7 for 40× slides).

### Channels
 - **ref_channel** / **moving_channel** (*default = None*) - alignment channel, index or name. Required only for multi-channel images.

### Registration
 - **n_keypoints** (*default = 4000*) - number of keypoints for the coarse feature-based registration.
 - **block_size** (*default = 4096*) - block size (pixels at `level`) for the block-wise refinement. Large blocks are faster and fine if local warping is small.
 - **block_step** (*default = 2048*) - step between blocks (pixels at `level`).
 - **pixel_size** (*default = None*) - full-resolution pixel size in µm. Overrides the value read from the file (OME `PhysicalSizeX`, SVS `MPP`, or TIFF/NDPI resolution tags). Used only for output metadata.

### Outputs
 - **save_merged** (*default = False*) - additionally save reference and registered moving image as one multi-channel OME-TIFF.

### QC
 - **save_crops** (*default = True*) - save random crops as red/green overlays (red = reference channel, green = registered moving channel, yellow = overlap).
 - **n_crops** (*default = 10*) - number of crops per pair. Positions are random but reproducible between runs.
 - **crop_size** (*default = 2000*) - side of a square crop in **full-resolution (level 0) pixels**, so a crop covers the same tissue area whatever `level` is used.
 - **save_qc_thumbs** (*default = True*) - save whole-slide downsampled QC images (see Output).
 - **qc_level** (*default = thumbnail*) - downsample `2**qc_level` from full resolution for the QC thumbnails. Must be ≥ `level`.
 - **qc_invert_moving** (*default = False*) - invert the moving channel in QC images only (useful for bright-background H&E vs dark-background DAPI).

## Output
For each pair, in `out_folder`:

| File | Content |
| ---- | ------- |
| `<name>_reference.ome.tif` | Reference image, all channels, at `level` (tiled, pyramidal, zlib compressed) |
| `<name>_moving_registered.ome.tif` | Moving image, all channels, warped onto the reference, at `level` |
| `<name>_merged.ome.tif` | Both images in one file (only with `--save_merged`) |
| `<name>_palom_transform.npz` | Transformation (see below) |
| `<name>_crop_<i>.png` | Random QC crops |
| `<name>_qc_ref.png` | Downsampled reference alignment channel |
| `<name>_qc_moving_raw.png` | Downsampled moving alignment channel, before registration |
| `<name>_qc_moving_registered.png` | Downsampled moving alignment channel, after registration |
| `<name>_qc_overlay_before.png` / `_after.png` | Red = reference, green = moving, before / after registration |
| `registration_summary.csv` | Batch mode only: status of every row |

Output images contain channel names and physical pixel size in the OME metadata.

The `.npz` file contains `block_affine_matrices`, `level`, `thumbnail`, `scale`, `ref_shape`, `moving_shape` (same keys as `palom_HE_DAPI.py`), plus `ref_channel`, `moving_channel` and, when available, `coarse_affine_matrix`. It can be used to warp points, e.g. with `warp_xenium_with_palom.py`.

## Troubleshooting
 - `TypeError: '<=' not supported between instances of 'str' and 'int'` - an unquoted argument with spaces (usually `--name`) or a misspelled flag (e.g. `--thumbnails`) shifted values into other parameters. Quote values with spaces and check flag names.
 - `... has N channels [...]. Choose the one to align with --ref_channel` - the image is multi-channel; pass `--ref_channel` / `--moving_channel`.
 - `[WARN] could not filter outlier block shifts` - (almost) all block shifts were identical, usually because `level` is too coarse. The run continues without outlier filtering; consider a finer `level`.

---

# H&E ↔ DAPI alignment (`palom_HE_DAPI.py`)

Prepare csv file with paths for both images and names of the datasets. Columns should have exactly the same name as in example *test_HE_DAPI_path.csv*

Run the code with default parameters:

`python palom_HE_DAPI.py test_HE_DAPI_path.csv pat/to/out_dir`

## Additional parameters
 - **level** (*default = 0*) - pyramid level of images to be aligned. Keep it as 0 if you want to have original spatial resolution. Larger number will results in downscaled images aligned
 - **thumbnail** (*default = 5*) - pyramid level of image that is used for alignment. As I understand this - this is the level at which you can extract meaningful image features for alignment
 - **save_random_crop**  (*default = False*) - whether save random FOVs png crop images from aligned images
 - **N_crops** (*default = 10*) - number of image crops saved per one registered image
 - **crop_size** (*default = 2000*) - size in pixels of one crop (it has quadratic shape)
 - **registration_direction** (*default="DAPI_ref_HE_moving"*) - choose whether you want DAPI or H&E to be reference image. Options are: "DAPI_ref_HE_moving", "HE_ref_DAPI_moving"

## Output
As output program saves merged image with one channel corresponds to DAPI image and other 3 to H&E image (R,G,B). It also saves npz file with transformation matrices and indexes (locations of tiles where those matrices should be used). Later it can be used to warp points

---

# Aligning Xenium dataset to H&E
If you want to align xenium object to H&E image use *palom_HE_DAPI* code with **registration_direction** = "HE_ref_DAPI_moving" (or `palom_align.py` with the H&E image as `ref_path` and the DAPI image as `moving_path`), and then output npz file can be used to warp xenium cell centroids and save h5ad anndata file with `warp_xenium_with_palom.py`.

## Command Line Arguments

### Required Arguments

### `--csv`

Path to the input CSV table containing sample metadata.

The CSV should contain at least:

| Column                 | Description                         |
| ---------------------- | ----------------------------------- |
| Sample name column     | Sample identifier                   |
| Xenium bundle column   | Path to Xenium bundle directory     |
| PALOM transform column | Path to PALOM transform `.npz` file |

### `--out_dir`

Output directory where warped AnnData files and optional  plots will be saved.

---

## Input Table Column Names

These parameters allow custom column names in the input CSV.

### `--sample_col`

Column containing sample names.

Default:

```bash
Name
```

---

### `--bundle_col`

Column containing paths to Xenium bundle directories.

Default:

```bash
xenium_bundle
```

---

### `--transform_col`

Column containing paths to PALOM transform `.npz` files.

Default:

```bash
palom_transform_npz
```

---

### `--image_col`

Column containing paths to reference images used for verification plots.

Default:

```bash
image_path
```

---

### `--pixel_size_um_col`

Column containing Xenium pixel size in microns.

If absent or missing for a sample, `--default_pixel_size_um` is used.

Default:

```bash
pixel_size_um
```

---

### `--default_pixel_size_um`

Default Xenium pixel size (microns per pixel) used when the CSV does not provide a value.

Default:

```bash
0.2125
```

---

### `--direction`

Direction of coordinate transformation.

Options:

| Value           | Description                                                         |
| --------------- | ------------------------------------------------------------------- |
| `moving_to_ref` | Warp coordinates from moving image space into reference image space |
| `ref_to_moving` | Warp coordinates from reference image space into moving image space |

Default:

```bash
moving_to_ref
```

---

### `--warp_mode`

Controls which PALOM transform is applied.

Options:

| Value         | Description                                                     |
| ------------- | --------------------------------------------------------------- |
| `local`       | Use PALOM local block-wise affine transformations (recommended) |
| `affine_only` | Use only the global affine transformation for debugging         |

Default:

```bash
local
```

---

### `--post_shift_x`

Additional X-coordinate shift (pixels) applied after warping.

Useful for manual fine adjustment, but dont recommend to use it unless it is necessary

Default:

```bash
0
```

---

### `--post_shift_y`

Additional Y-coordinate shift (pixels) applied after warping.

Useful for manual fine adjustment, but dont recommend to use it unless it is necessary

Default:

```bash
0
```

---

# AnnData Output Parameters

### `--out_pixels_key`

Name of the AnnData `.obsm` entry used to store warped coordinates in pixel units.

Default:

```bash
spatial_palom_pixels
```

---

### `--out_microns_key`

Name of the AnnData `.obsm` entry used to store warped coordinates in micron units.

Default:

```bash
spatial_palom_microns
```

---

# Verification Plot Parameters

### `--skip_plots`

Disable generation of verification overlay plots.

When enabled, only warped AnnData files are produced.

---

### `--plot_downscale`

Requested image downsampling factor used during plotting. Larger values reduce memory usage and plotting time.

Default:

```bash
10
```

---

### `--plot_channel`

Image channel to display in verification plots.

Default:

```bash
0
```

---

### `--point_size`

Marker size used when plotting warped cell coordinates.

Default:

```bash
0.2
```

---

### `--plot_reader`

Image reader used for generating verification plots.

Options:

| Value      | Description                                              |
| ---------- | -------------------------------------------------------- |
| `tifffile` | Uses TIFF pyramids and zarr-backed reading (recommended) |
| `palom`    | Uses PALOM image reader                                  |

Default:

```bash
tifffile
```

---

### `--max_plot_pixels`

Maximum number of image pixels allowed in the plotting image after downsampling.

Used to prevent excessive memory usage.

Default:

```bash
16000000
```

---

### `--max_plot_points`

Maximum number of cells plotted.

If the dataset contains more cells than this value, a reproducible random subset is displayed.

Special value:

```bash
0
```

means plot all cells.

Default:

```bash
250000
```

---

# Outputs

For each sample the script generates:

## Warped AnnData

```text
<sample_name>_palom_warped.h5ad
```

Containing:

* Original Xenium data
* `obsm["spatial_pixels"]`
* Warped coordinates in `obsm[<out_pixels_key>]`
* Warped coordinates in `obsm[<out_microns_key>]`

---

## Verification Plot (optional)

```text
<sample_name>_warped_points_overlay.png
```

Overlay of warped cell centroids on the reference image (usually H&E) used to visually assess registration quality.

---

## Example of usage

```bash
python warp_xenium_with_palom.py \
    --csv samples.csv \
    --out_dir warped_output \
    --direction moving_to_ref \
    --warp_mode local \
    --plot_downscale 20
```
