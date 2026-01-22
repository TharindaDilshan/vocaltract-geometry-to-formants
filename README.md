# Vocal Tract Area Function and Formant Estimation

This repository provides a **geometry-based pipeline** for estimating vocal-tract
**area functions** and the corresponding **formant frequencies (F1–F4)** from a
3D airway mesh (STL).

The workflow is designed for **speech acoustics research** and bridges modern
3D vocal-tract geometries (e.g. MRI-derived meshes) with classical
area-function-based acoustic models.

---

## Overview

The pipeline consists of three main stages:

1. **Centerline extraction**  
   A robust, semi-automated method extracts a smooth centerline through the
   *main airway* using a distance-to-wall–weighted shortest path.

2. **Area function computation**  
   Cross-sectional areas are computed along the centerline using planes
   orthogonal to the local tangent and voxel-based interior sampling.

3. **Formant estimation**  
   The area function is converted into formant frequencies (F1–F4) using a
   classical **1D lossless acoustic tube model** (transfer-matrix / waveguide
   approach).

---

## Features

- Works directly on **clean, watertight, closed STL meshes**
- Semi-automated endpoint selection (glottis & lips)
- Robust centerline extraction (avoids midsagittal heuristics)
- Area function derived directly from 3D geometry
- Interpretable formant estimation

---

## Input Requirements

- STL mesh representing the **airway volume only**
- Mesh must be:
  - Watertight
  - Closed at lips and glottis
  - Single connected component (main airway only)

Units may be **mm or m**

---

## Pipeline Description

### 1. Centerline Extraction

- The airway is voxelized into a binary volume.
- A distance-to-wall field is computed.
- A minimum-cost path is found between user-selected endpoints:
  
  - Cost ∝ inverse distance to wall  
  - Path prefers the medial region of the tract

![Output visualization](output/centerline.png)

---

### 2. Area Function Computation

- The centerline is resampled at uniform arc-length spacing.
- At each point:
  - A local tangent is estimated
  - A cross-sectional plane orthogonal to the tangent is defined
  - The interior area is computed using voxel sampling

The output is a standard **area function**:

---

### 3. Formant Estimation

Formants are estimated using a **1D lossless acoustic tube model**:

- Vocal tract modeled as concatenated tube segments
- Boundary conditions:
  - Glottis: rigid (closed)
  - Lips: pressure-release (open, with end correction)
- Acoustic response computed via **transfer matrices**
- Formants identified as resonances (peaks) of the input impedance


## Outputs

- `centerline_xyz.txt`  
  3D centerline coordinates (x, y, z)

- `area_function.txt`  
  Arc length `s` and cross-sectional area `A(s)`


## Limitations

- Plane-wave (1D) acoustics only
- No side-branch modeling
- No wall compliance or viscothermal losses
- This code is not a replacement for 3D FEM, but a complementary, interpretable baseline.