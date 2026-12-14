"""From-scratch implementations of the Digital Image Processing course
algorithms. Library calls are used only for array arithmetic (NumPy); every
image-processing step is written out here so it can be explained line by line.

Module          Lecture   Contents
--------------  --------  -----------------------------------------------
interpolation   5         nearest / bilinear / bicubic, resize, affine warp
registration    5         translation estimation for alignment
arithmetic      5, 6      averaging, subtraction, shading correction, ROI,
                          scaling to range, set operations
bitplane        7         bit-plane slicing, MSB compression
histogram       8         histogram, equalization, matching
filters         8, 9,     correlation/convolution, mean filters, order-
                11, 12    statistics filters, adaptive filters
edges           9         derivatives, Sobel / Prewitt / Roberts, Laplacian
noise           10, 11    noise PDFs, generators, parameter estimation
components      3         4- / 8-connected component labelling
"""
from . import (arithmetic, bitplane, components, edges, filters, histogram,  # noqa: F401
               interpolation, noise, registration)
from ._util import as_float, to_uint8  # noqa: F401
