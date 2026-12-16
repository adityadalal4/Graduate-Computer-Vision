# Graduate Computer Vision & Computational Photography

**Classical and generative computer vision, implemented from scratch.** These are my projects for
**CIS 5810: Computer Vision & Computational Photography** at the University of Pennsylvania (Fall 2026).
They span edge detection, multi-resolution image blending, panorama stitching, face morphing and a
latent diffusion model trained to generate faces.

Every core algorithm is written by hand in NumPy/SciPy (and PyTorch for diffusion). OpenCV is only used
for image I/O, resizing and SIFT keypoints.

<p align="center">
  <img src="assets/canny_pipeline.png" alt="Canny edge detection: raw image, non-max suppression, final edges" width="720">
</p>

## Projects

| # | Project | What it does | Core techniques |
| --- | --- | --- | --- |
| 2 | [**Canny Edge Detection**](CIS_5810_Fall2026_Project_2_Canny_Edge_ADalal.zip) | Finds clean, one-pixel-wide object edges in natural images. | Gaussian smoothing, Sobel gradients, sub-pixel non-maximum suppression, hysteresis thresholding |
| 3 | [**Laplacian Pyramid Blending**](CIS_5810_Project_3_Laplacian_Blending_Student_Template_V2.ipynb) | Seamlessly fuses two images, such as the classic apple–orange. | Gaussian kernels, `reduce`/`expand`, Gaussian & Laplacian pyramids, mask-weighted combination, pyramid collapse |
| 4 | [**Homography: Panoramas & Rectification**](CIS_5810_Project_4_Homography_Student_Files_V2%20%281%29/CIS_5810_Project_4_Homography_Student_Files_V2/CIS_5810_Project_4_Homography_Adity_Fall.ipynb) | Stitches overlapping photos into a panorama and removes perspective from a tilted view. | SIFT features, ratio-test matching, DLT homography via SVD, RANSAC, warping and blending |
| 5 | [**Image Morphing**](CIS_5810_Project_5_Image_Morphing_Student_Files_V2/CIS_5810_Project_5_Image_Morphing_Student_Files_V2/CIS_5810_Project_5_Image_Morphing.ipynb) | Smoothly morphs one face into another as an animation. | Delaunay triangulation, per-triangle affine warps with barycentric coordinates, bilinear interpolation, cross-dissolve |
| – | [**Latent Diffusion Models**](CIS5810_Diffusion_Student%20%281%29.ipynb) | Trains a model that generates new 128×128 faces from noise, optionally smiling or not. | Latent diffusion (TAESD), v-prediction, UNet, DDPM & DDIM sampling, classifier-free guidance, SDEdit |

## Gallery

### Canny edge detection
<p align="center"><img src="assets/canny_coins.png" alt="Coins and their detected edges" width="600"></p>

### Laplacian pyramid blending
<p align="center">
  <img src="apple.png" alt="Apple" width="220">
  <img src="orange.png" alt="Orange" width="220">
  <img src="blended_image.png" alt="Apple and orange blended seamlessly" width="220">
</p>

### Panorama stitching & perspective correction
<p align="center">
  <img src="assets/homography_matches.png" alt="RANSAC inlier matches between two Yosemite photos" width="430">
  <img src="assets/homography_stitched.png" alt="Stitched Yosemite panorama" width="390">
</p>
<p align="center"><img src="assets/homography_rectified.png" alt="Chessboard photographed at an angle, corrected to a top-down view" width="320"></p>

### Face morphing
<p align="center"><img src="CIS_5810_Project_5_Image_Morphing_Student_Files_V2/CIS_5810_Project_5_Image_Morphing_Student_Files_V2/output.gif" alt="Animated face morph" width="200"></p>

## Technical details

<details>
<summary><b>Project 2: Canny Edge Detection</b></summary>

- **Derivatives:** smooth the grayscale image with a Gaussian and convolve with Sobel filters to get the gradient magnitude and orientation.
- **Non-maximum suppression:** keep a pixel only if its magnitude beats both neighbors along the gradient direction. The neighbors are sampled with bilinear interpolation (`interp2`) rather than rounded to the nearest pixel.
- **Hysteresis:** strong edges above a high threshold seed the result, and weak edges above a low threshold are kept only if they connect to a strong edge. Thresholds were tuned across the test images.
- **Output:** edge maps for 14 test images, in the `Results/` folder inside the zip.
</details>

<details>
<summary><b>Project 3: Laplacian Pyramid Blending</b></summary>

- `reduce()` blurs with a Gaussian kernel and downsamples by 2; `expand()` upsamples by 2 and interpolates.
- `gaussian_pyramid()` repeatedly reduces; `laplacian_pyramid()` stores the detail lost at each level (`G[i] − expand(G[i+1])`).
- `combine()` mixes the two Laplacian pyramids level by level, weighted by a Gaussian pyramid of the blend mask. Low frequencies blend over a wide region and fine detail over a narrow one, which hides the seam.
- `collapse()` rebuilds the image by expanding and adding back up the pyramid.
</details>

<details>
<summary><b>Project 4: Homography</b></summary>

- **Features:** SIFT keypoints and descriptors, matched with Lowe's ratio test.
- **Homography:** Direct Linear Transform with at least 4 correspondences, solved as the null space of the constraint matrix via SVD.
- **RANSAC:** repeatedly fits homographies to random 4-point samples and keeps the one with the most inliers under a reprojection threshold.
- **Stitching:** warps one image into the other's frame and blends the overlap into a single panorama.
- **Rectification:** maps a tilted chessboard to a fronto-parallel, top-down view.
</details>

<details>
<summary><b>Project 5: Image Morphing</b></summary>

- **Triangulation:** for each frame, the corresponding keypoints are interpolated by `warp_frac` and re-triangulated with Delaunay.
- **Warping:** for each intermediate frame, every pixel finds its triangle, gets barycentric coordinates from the inverted triangle matrix (`matrixABC`), and maps back into both source images, sampled with bilinear interpolation.
- **Blending:** shape (`warp_frac`) and color (`dissolve_frac`) are interpolated together and exported as animated GIFs, including custom morphs with hand-picked keypoints.
</details>

<details>
<summary><b>Latent Diffusion Models</b></summary>

- **Data & latent space:** 10,000 aligned CelebA faces at 128×128, with a binary *Smiling* label. A frozen, pretrained TAESD autoencoder compresses each face to a 4×16×16 latent, and the diffusion model works on standardized latents.
- **Forward process:** T = 1000 steps with a linear β schedule from 1e-4 to 0.02, sampled in closed form.
- **Training:** a UNet with sinusoidal timestep embeddings predicts the **velocity** *v* (Salimans & Ho, 2022) instead of the noise, which keeps the target at unit scale at every step. Labels are dropped 10% of the time so one model learns both conditional and unconditional generation.
- **Sampling:** ancestral DDPM sampling, and deterministic 50-step DDIM sampling with **classifier-free guidance** to control the *Smiling* attribute.
- **Analysis & applications:** per-timestep loss analysis, guidance maps showing where guidance changes the image, a nearest-neighbor memorization check against the training set, and **SDEdit**, which turns pixelated images into realistic faces.
</details>

## Running the notebooks

The notebooks were developed in **Google Colab**, and the earlier projects mount Google Drive to load their images.

```bash
pip install numpy scipy matplotlib pillow opencv-python imageio
# Diffusion project only:
pip install torch diffusers gdown
```

The diffusion notebook downloads its dataset (`faces_latent.npz`) automatically and needs a GPU for training.

## Repository layout

```
├── CIS_5810_Fall2026_Project_2_Canny_Edge_ADalal.zip           # Canny notebook + result images
├── CIS_5810_Project_3_Laplacian_Blending_...ipynb              # Laplacian blending
│   apple.png, orange.png, blended_image.png, *.npy             #   inputs, output, test arrays
├── CIS_5810_Project_4_Homography_Student_Files_V2 (1)/         # Homography notebook + images
├── CIS_5810_Project_5_Image_Morphing_Student_Files_V2/         # Morphing notebook, keypoints, GIFs
├── CIS5810_Diffusion_Student (1).ipynb                         # Latent diffusion
└── assets/                                                     # README figures
```

## Author

**Aditya Dalal**, MSE Robotics, University of Pennsylvania · [Portfolio](https://adityadalal4.github.io) · [GitHub](https://github.com/adityadalal4)

*Starter code, datasets and assignment structure were provided by the CIS 5810 course staff; the implementations are my own.*
