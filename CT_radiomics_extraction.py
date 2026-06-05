# -*- coding: utf-8 -*-
"""
ct_radiomics_pipeline.py

CT Radiomics Feature Extraction Pipeline for Nasopharyngeal Carcinoma (NPC)

Overview
--------
This script implements a two-stage pipeline:
  1. DICOM-to-NIfTI conversion: reads CT DICOM series and paired RTSTRUCT
     contour files, converts them to NIfTI volumes, and resamples to
     isotropic 1 mm³ spacing.
  2. Radiomic feature extraction: applies PyRadiomics to extract handcrafted
     features from the original and resampled CT/GTV pairs.

Dependencies
------------
    Python >= 3.7
    pydicom, SimpleITK, nibabel, numpy, scipy, scikit-image,
    pandas, pyradiomics

Usage
-----
    Adjust the DATA_PATH, DATA_SAVE, and EXCEL_FILE variables at the bottom
    of this script to point to your local data directories before running.
"""

import os
import re
import numpy as np
import pydicom
import SimpleITK as sitk
import pandas as pd
from scipy.ndimage import binary_fill_holes
from skimage.draw import polygon
from radiomics import featureextractor


# =============================================================================
# Section 1: Image resampling
# =============================================================================

def resample_image(image, new_spacing, interpolator):
    """
    Resample a SimpleITK image to a new voxel spacing.

    Parameters
    ----------
    image : sitk.Image
    new_spacing : list of float
        Target voxel spacing in mm, e.g. [1.0, 1.0, 1.0].
    interpolator : sitk interpolator constant
        Use sitk.sitkLinear for CT intensity images and
        sitk.sitkNearestNeighbor for binary masks.

    Returns
    -------
    sitk.Image
        Resampled image with the last slice patched if empty.
    """
    original_size = image.GetSize()
    original_spacing = image.GetSpacing()

    new_size = [
        int(round(original_size[i] * (original_spacing[i] / new_spacing[i])))
        for i in range(3)
    ]

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(new_spacing)
    resample.SetSize(new_size)
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(image.GetPixelIDValue())
    resample.SetInterpolator(interpolator)

    resampled_image = resample.Execute(image)

    # Patch artefact: if the final slice is blank, copy the penultimate slice
    arr = sitk.GetArrayFromImage(resampled_image)
    if len(set(arr[-1].flatten())) == 1:
        arr[-1] = arr[-2]
    result = sitk.GetImageFromArray(arr)
    result.CopyInformation(resampled_image)

    return result


# =============================================================================
# Section 2: DICOM utilities
# =============================================================================

def load_ct_slices(ct_folder, desired_thickness=2.5):
    """
    Load CT DICOM slices matching a specified slice thickness.

    Parameters
    ----------
    ct_folder : str
        Directory containing CT DICOM files.
    desired_thickness : float
        Slice thickness in mm to filter on (default 2.5 mm).

    Returns
    -------
    list of pydicom.Dataset
        Matching DICOM slice datasets.
    """
    slices = []
    for filename in os.listdir(ct_folder):
        filepath = os.path.join(ct_folder, filename)
        if not filepath.lower().endswith('.dcm'):
            continue
        try:
            ds = pydicom.dcmread(filepath)
            if hasattr(ds, 'SliceThickness') and ds.SliceThickness == desired_thickness:
                slices.append(ds)
        except Exception as e:
            print(f"  Could not read {filename}: {e}")
    return slices


def get_unique_slice_thicknesses(ct_folder):
    """
    Return the set of distinct slice thicknesses present in a DICOM folder.
    Used as a fallback when the preferred thickness is unavailable.
    """
    thicknesses = set()
    for root, _, files in os.walk(ct_folder):
        for f in files:
            try:
                ds = pydicom.dcmread(os.path.join(root, f))
                thicknesses.add(float(ds.SliceThickness))
            except Exception:
                pass
    return thicknesses


# =============================================================================
# Section 3: CT volume → NIfTI conversion
# =============================================================================

def convert_ct_to_nifti(dicom_slices, output_path,
                         hu_min=-200, hu_max=200):
    """
    Convert a list of CT DICOM slices to a NIfTI file.

    Hounsfield Units are clipped to [hu_min, hu_max] to focus on
    soft-tissue contrast, which is appropriate for NPC primary tumour
    delineation.

    Parameters
    ----------
    dicom_slices : list of pydicom.Dataset
    output_path : str
        Full path for the output .nii file.
    hu_min, hu_max : int
        HU clipping range (default: [-200, 200]).
    """
    slices = sorted(dicom_slices, key=lambda s: s.ImagePositionPatient[2])
    first = slices[0]

    origin = first.ImagePositionPatient
    spacing = (first.PixelSpacing[0], first.PixelSpacing[1], first.SliceThickness)
    orientation = np.array(first.ImageOrientationPatient).reshape(2, 3)
    row_cos = orientation[0]
    col_cos = orientation[1]
    norm_cos = np.cross(row_cos, col_cos)
    direction = np.stack((row_cos, col_cos, norm_cos), axis=1).flatten()

    pixel_array = np.empty(
        (first.Rows, first.Columns, len(slices)), dtype=np.float32
    )
    for idx, sl in enumerate(slices):
        hu = sl.pixel_array * first.RescaleSlope + first.RescaleIntercept
        pixel_array[:, :, idx] = np.clip(hu, hu_min, hu_max).astype(np.int16)

    # SimpleITK expects (slices, rows, cols) array order
    nii = sitk.GetImageFromArray(np.transpose(pixel_array, (2, 0, 1)))
    nii.SetOrigin(origin)
    nii.SetSpacing(spacing)
    nii.SetDirection(direction)
    sitk.WriteImage(nii, output_path)


# =============================================================================
# Section 4: GTV contour → NIfTI mask conversion
# =============================================================================

def extract_gtv_mask(structure_file, ct_slices, roi_name, output_path):
    """
    Rasterise an RTSTRUCT GTV contour onto the CT grid and save as NIfTI.

    The function:
      - Locates the named ROI in the RTSTRUCT file by exact name match.
      - Projects each contour plane onto the nearest CT slice.
      - Fills polygonal contours using skimage.draw.polygon.
      - Interpolates empty intermediate slices as the average of neighbours.

    Parameters
    ----------
    structure_file : str
        Path to the RTSTRUCT DICOM file.
    ct_slices : list of pydicom.Dataset
        Sorted CT slice datasets (used for spatial reference).
    roi_name : str
        Exact ROI name to extract (e.g. 'GTV').
    output_path : str
        Full path for the output binary mask .nii file.

    Raises
    ------
    ValueError
        If the named ROI is not found in the RTSTRUCT.
    """
    structure = pydicom.dcmread(structure_file)

    # Find the ROI number for the requested structure name
    roi_number = None
    for roi in structure.StructureSetROISequence:
        if roi.ROIName == roi_name:
            roi_number = roi.ROINumber
            break
    if roi_number is None:
        raise ValueError(f"ROI '{roi_name}' not found in RTSTRUCT.")

    # Find the matching contour sequence
    gtv_contours = None
    for roi_contour in structure.ROIContourSequence:
        if roi_contour.ReferencedROINumber == roi_number:
            gtv_contours = roi_contour.ContourSequence
            break
    if gtv_contours is None:
        raise ValueError(f"No contour data found for ROI '{roi_name}'.")

    ct_slices = sorted(ct_slices, key=lambda s: s.ImagePositionPatient[2])
    ct_z_positions = [s.ImagePositionPatient[2] for s in ct_slices]

    first = ct_slices[0]
    origin = np.array(first.ImagePositionPatient)
    spacing = (first.PixelSpacing[0], first.PixelSpacing[1], first.SliceThickness)
    orientation = np.array(first.ImageOrientationPatient).reshape(2, 3)
    row_cos = orientation[0]
    col_cos = orientation[1]
    norm_cos = np.cross(row_cos, col_cos)
    direction = np.stack((row_cos, col_cos, norm_cos), axis=1).flatten()

    mask = np.zeros((first.Rows, first.Columns, len(ct_slices)), dtype=np.uint8)

    # Group contour points by their z-coordinate (one plane per slice)
    contours_by_z = {}
    for contour in gtv_contours:
        pts = np.array(contour.ContourData).reshape(-1, 3)
        for pt in pts:
            contours_by_z.setdefault(pt[2], []).append(pt)

    for z, points in contours_by_z.items():
        slice_idx = int(np.argmin(np.abs(np.array(ct_z_positions) - z)))
        pixel_coords = np.array([
            ((p[1] - origin[1]) / spacing[1],
             (p[0] - origin[0]) / spacing[0])
            for p in points
        ], dtype=np.int32)

        if len(pixel_coords) < 3:
            continue

        rr, cc = polygon(pixel_coords[:, 0], pixel_coords[:, 1],
                         mask[:, :, slice_idx].shape)
        mask[rr, cc, slice_idx] = 1

    # Fill empty intermediate slices by averaging neighbours
    for i in range(1, mask.shape[2] - 1):
        if mask[:, :, i].sum() == 0:
            mask[:, :, i] = (mask[:, :, i - 1] + mask[:, :, i + 1]) // 2

    mask = np.transpose(mask, (2, 0, 1))  # → (slices, rows, cols)

    nii = sitk.GetImageFromArray(mask)
    nii.SetOrigin(first.ImagePositionPatient)
    nii.SetSpacing(spacing)
    nii.SetDirection(direction)
    sitk.WriteImage(nii, output_path)


# =============================================================================
# Section 5: Main conversion loop (DICOM → NIfTI)
# =============================================================================

def run_dicom_to_nifti(data_df, data_path, save_path,
                        preferred_thickness=2.5,
                        new_spacing=(1.0, 1.0, 1.0)):
    """
    Iterate over a cohort spreadsheet and convert each case to NIfTI.

    Expected spreadsheet columns
    ----------------------------
    'rtstruct_path' : str
        Full path to the RTSTRUCT DICOM file.
    'roi_name' : str
        GTV ROI name to extract.

    The CT folder is assumed to be a 'CT/' subfolder relative to the
    RTSTRUCT's parent directory. Adjust the path logic below to match
    your local directory structure.

    Parameters
    ----------
    data_df : pd.DataFrame
    data_path : str
        Root directory containing patient DICOM data.
    save_path : str
        Root directory where NIfTI outputs will be written.
    preferred_thickness : float
        Preferred CT slice thickness in mm.
    new_spacing : tuple of float
        Isotropic target voxel spacing for resampling.
    """
    errors = []

    for i, row in data_df.iterrows():
        struct_path = row['rtstruct_path']
        roi_name = row['roi_name']

        if not struct_path:
            print(f"[{i}] No RTSTRUCT path — skipping.")
            continue

        # Derive paths from directory structure — adapt to your layout
        struct_dir = os.path.dirname(struct_path)
        ct_folder = os.path.join(struct_dir, 'CT')
        case_id = os.path.basename(struct_dir)
        out_dir = os.path.join(save_path, case_id)
        os.makedirs(out_dir, exist_ok=True)

        ct_out = os.path.join(out_dir, 'ct.nii')
        gtv_out = os.path.join(out_dir, 'gtv.nii')
        ct_resampled_out = os.path.join(out_dir, 'ct_resampled.nii')
        gtv_resampled_out = os.path.join(out_dir, 'gtv_resampled.nii')

        # Load CT slices at the preferred thickness; fall back if unavailable
        ct_slices = load_ct_slices(ct_folder, preferred_thickness)
        if not ct_slices:
            thicknesses = get_unique_slice_thicknesses(ct_folder)
            if len(thicknesses) == 1:
                ct_slices = load_ct_slices(ct_folder, thicknesses.pop())
                errors.append({'case': case_id,
                               'note': f'Fallback thickness {thicknesses}'})
            else:
                errors.append({'case': case_id,
                               'note': f'Inconsistent thicknesses: {thicknesses}'})
                continue

        try:
            convert_ct_to_nifti(ct_slices, ct_out)
        except Exception as e:
            errors.append({'case': case_id, 'note': f'CT conversion failed: {e}'})
            continue

        try:
            extract_gtv_mask(struct_path, ct_slices, roi_name, gtv_out)
        except Exception as e:
            errors.append({'case': case_id, 'note': f'GTV conversion failed: {e}'})
            continue

        # Resample both volumes to isotropic spacing
        ct_img = sitk.ReadImage(ct_out)
        gtv_img = sitk.ReadImage(gtv_out)
        sitk.WriteImage(
            resample_image(ct_img, list(new_spacing), sitk.sitkLinear),
            ct_resampled_out
        )
        sitk.WriteImage(
            resample_image(gtv_img, list(new_spacing), sitk.sitkNearestNeighbor),
            gtv_resampled_out
        )
        print(f"[{i}] {case_id} — done.")

    return pd.DataFrame(errors)


# =============================================================================
# Section 6: Radiomic feature extraction
# =============================================================================

def extract_radiomics(nifti_root, bin_width=25):
    """
    Extract PyRadiomics features from NIfTI CT/GTV pairs.

    Features are extracted twice per case:
      - From the original (non-resampled) CT and GTV.
      - From the isotropically resampled CT and GTV.

    Parameters
    ----------
    nifti_root : str
        Root directory containing one subdirectory per patient,
        each holding ct.nii / gtv.nii / ct_resampled.nii / gtv_resampled.nii.
    bin_width : int
        Intensity bin width for radiomics discretisation (default: 25 HU).

    Returns
    -------
    df_original, df_resampled : pd.DataFrame
        Feature tables with one row per patient.
    """
    settings = {'binWidth': bin_width}
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)

    records_orig = []
    records_res = []

    cases = [
        d for d in os.listdir(nifti_root)
        if os.path.isdir(os.path.join(nifti_root, d))
    ]

    for i, case_id in enumerate(cases):
        case_dir = os.path.join(nifti_root, case_id)

        ct_file = os.path.join(case_dir, 'ct.nii')
        gtv_file = os.path.join(case_dir, 'gtv.nii')
        ct_res_file = os.path.join(case_dir, 'ct_resampled.nii')
        gtv_res_file = os.path.join(case_dir, 'gtv_resampled.nii')

        for label, img, mask, store in [
            ('original', ct_file, gtv_file, records_orig),
            ('resampled', ct_res_file, gtv_res_file, records_res),
        ]:
            try:
                features = extractor.execute(img, mask)
                row = {k: v for k, v in features.items()}
            except Exception as e:
                print(f"  [{case_id}] {label} extraction failed: {e}")
                row = {}

            row['case_id'] = case_id
            store.append(row)

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(cases)} cases.")

    df_orig = pd.DataFrame(records_orig)
    df_res = pd.DataFrame(records_res)

    # Move case_id to the first column
    for df in (df_orig, df_res):
        cols = ['case_id'] + [c for c in df.columns if c != 'case_id']
        df[:] = df[cols]

    return df_orig, df_res


# =============================================================================
# Entry point — adjust paths before running
# =============================================================================

if __name__ == '__main__':

    # -----------------------------------------------------------------
    # Paths — replace with your local directories
    # -----------------------------------------------------------------
    DICOM_ROOT = '/path/to/dicom/data'          # root of DICOM input
    NIFTI_ROOT = '/path/to/nifti/output'        # where NIfTI files are saved
    COHORT_EXCEL = '/path/to/cohort_info.xlsx'  # spreadsheet with case metadata

    # Expected columns: 'rtstruct_path', 'roi_name'
    cohort_df = pd.read_excel(COHORT_EXCEL)

    # -----------------------------------------------------------------
    # Stage 1: DICOM → NIfTI conversion + resampling
    # -----------------------------------------------------------------
    print("=== Stage 1: DICOM to NIfTI conversion ===")
    error_log = run_dicom_to_nifti(
        data_df=cohort_df,
        data_path=DICOM_ROOT,
        save_path=NIFTI_ROOT,
        preferred_thickness=2.5,
        new_spacing=(1.0, 1.0, 1.0),
    )
    error_log.to_excel(os.path.join(NIFTI_ROOT, 'conversion_errors.xlsx'),
                       index=False)

    # -----------------------------------------------------------------
    # Stage 2: Radiomic feature extraction
    # -----------------------------------------------------------------
    print("\n=== Stage 2: Radiomic feature extraction ===")
    df_original, df_resampled = extract_radiomics(
        nifti_root=NIFTI_ROOT,
        bin_width=25,
    )
    df_original.to_excel(os.path.join(NIFTI_ROOT, 'features_original.xlsx'),
                         index=False)
    df_resampled.to_excel(os.path.join(NIFTI_ROOT, 'features_resampled.xlsx'),
                          index=False)
    print("Done.")