Support :code:`array_backend` in :code:`H5Partition.get_macrotile`
==================================================================

* Accept and forward :code:`array_backend` in :code:`H5Partition.get_macrotile`,
  and fix multi-partition ROI slicing, chunked-ROI tiling, and non-2D signal
  shapes so :func:`~libertem.contrib.daskadapter.make_dask_array` works on
  HDF5 datasets (:issue:`1664`).
