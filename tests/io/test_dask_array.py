import os

import h5py
import numpy as np
import pytest
from sparseconverter import CUDA, NUMPY, SPARSE_COO, for_backend

from libertem.contrib.daskadapter import make_dask_array
from libertem.api import Context
from libertem.io.dataset.memory import MemoryDataSet

from utils import _mk_random


def test_dask_array():
    data = _mk_random(size=(16, 16, 16, 16))
    dataset = MemoryDataSet(
        data=data,
        tileshape=(16, 16, 16),
        num_partitions=2,
    )
    (da, workers) = make_dask_array(dataset)
    assert np.allclose(
        da.compute(workers=workers, scheduler='single-threaded'),
        data
    )
    assert np.allclose(
        da.sum().compute(workers=workers, scheduler='single-threaded'),
        data.sum()
    )
    assert da.shape == data.shape


def test_dask_array_2(dask_executor):
    # NOTE: keep in sync with the example in docs/source/api.rst!
    # Construct a Dask array from the dataset
    # The second return value contains information
    # on workers that hold parts of a dataset in local
    # storage to ensure optimal data locality
    ctx = Context(executor=dask_executor)
    dataset = ctx.load("memory", datashape=(16, 16, 16), sig_dims=2)
    dask_array, workers = make_dask_array(dataset)

    # Use the Dask.distributed client of LiberTEM, since it may not be
    # the default client:
    ctx.executor.client.compute(
        dask_array.sum(axis=(-1, -2))
    ).result()


def test_dask_array_with_roi_1():
    data = _mk_random(size=(16, 16, 16, 16))
    dataset = MemoryDataSet(
        data=data,
        tileshape=(16, 16, 16),
        num_partitions=2,
    )
    roi = np.zeros(dataset.shape.nav, dtype=bool)
    roi[0, 0] = True
    (da, workers) = make_dask_array(dataset, roi=roi)
    assert np.allclose(
        da.compute(workers=workers, scheduler='single-threaded'),
        data[0, 0]
    )
    assert da.shape == (1, 16, 16)


def test_dask_array_with_roi_2():
    data = _mk_random(size=(16, 16, 16, 16))
    dataset = MemoryDataSet(
        data=data,
        tileshape=(16, 16, 16),
        num_partitions=2,
    )

    sparse_roi = np.random.choice([True, False], size=dataset.shape.nav, p=[0.1, 0.9])
    (da, workers) = make_dask_array(dataset, roi=sparse_roi)
    assert np.allclose(
        da.compute(workers=workers, scheduler='single-threaded'),
        data[sparse_roi]
    )
    assert da.shape == (np.count_nonzero(sparse_roi), 16, 16)


@pytest.mark.parametrize("array_backend", [None, NUMPY, CUDA, SPARSE_COO])
def test_dask_array_hdf5(lt_ctx, tmpdir_factory, array_backend):
    datadir = tmpdir_factory.mktemp('data')
    filename = os.path.join(datadir, 'dask-hdf5.h5')
    data = _mk_random(size=(8, 8, 4, 4), dtype=np.float32)

    with h5py.File(filename, "w") as f:
        f.create_dataset("data", data=data)

    frame_bytes = 4 * 4 * np.dtype(np.float32).itemsize
    dataset = lt_ctx.load("hdf5", path=filename, target_size=16 * frame_bytes)
    assert len(list(dataset.get_partitions())) == 4

    da, workers = make_dask_array(dataset, array_backend=array_backend)
    assert da.shape == data.shape

    computed = da.compute(workers=workers, scheduler='single-threaded')
    assert np.allclose(for_backend(computed, NUMPY), data)

    sliced = da[1, 2].compute(workers=workers, scheduler='single-threaded')
    assert np.allclose(for_backend(sliced, NUMPY), data[1, 2])


@pytest.mark.parametrize("chunks", [None, (2, 2, 2, 2)])
def test_dask_array_hdf5_with_roi(lt_ctx, tmpdir_factory, chunks):
    datadir = tmpdir_factory.mktemp('data')
    filename = os.path.join(datadir, 'dask-hdf5-roi.h5')
    data = _mk_random(size=(8, 8, 4, 4), dtype=np.float32)

    with h5py.File(filename, "w") as f:
        f.create_dataset("data", data=data, chunks=chunks)

    frame_bytes = 4 * 4 * np.dtype(np.float32).itemsize
    dataset = lt_ctx.load("hdf5", path=filename, target_size=16 * frame_bytes)
    assert len(list(dataset.get_partitions())) > 1

    # Single-frame ROI
    single_roi = np.zeros(dataset.shape.nav, dtype=bool)
    single_roi[0, 0] = True
    da, workers = make_dask_array(dataset, roi=single_roi)
    assert da.shape == (1, 4, 4)
    assert np.allclose(
        da.compute(workers=workers, scheduler='single-threaded'),
        data[single_roi],
    )

    # Multi-partition ROI with an empty middle partition
    roi = np.zeros(dataset.shape.nav, dtype=bool)
    roi[0, [0, 5]] = True
    roi[6, [1, 7]] = True
    da, workers = make_dask_array(dataset, roi=roi)
    assert da.shape == (4, 4, 4)
    assert np.allclose(
        da.compute(workers=workers, scheduler='single-threaded'),
        data[roi],
    )


@pytest.mark.parametrize(
    "shape, sig_dims", [
        ((8, 8, 6), 1),
        ((4, 4, 3, 4, 5), 3),
    ],
)
def test_dask_array_hdf5_sig_dims(lt_ctx, tmpdir_factory, shape, sig_dims):
    datadir = tmpdir_factory.mktemp('data')
    filename = os.path.join(datadir, f'dask-hdf5-sig{sig_dims}.h5')
    data = _mk_random(size=shape, dtype=np.float32)

    with h5py.File(filename, "w") as f:
        f.create_dataset("data", data=data)

    sig_size = int(np.prod(shape[-sig_dims:]))
    frame_bytes = sig_size * np.dtype(np.float32).itemsize
    dataset = lt_ctx.load("hdf5", path=filename, sig_dims=sig_dims, target_size=8 * frame_bytes)
    da, workers = make_dask_array(dataset)
    assert da.shape == shape
    assert np.allclose(
        da.compute(workers=workers, scheduler='single-threaded'),
        data,
    )
