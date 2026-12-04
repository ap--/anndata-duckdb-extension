#!/usr/bin/env python3
"""
Create test files whose chunk indexes (v1 B-trees) take unusual shapes, for reading them past HDF5
(H5ReadChunkIndexes in src/h5_format.cpp). Both hold the same CSR matrix in X (n_obs=300, n_vars=50, ~3,000 nonzeros,
gzip chunks of 8 elements, so ~381 chunks per array, and indptr in chunks of 16) and in layers/corrupt, whose data
has Fletcher-32 checksums and one byte of its last chunk flipped (only a read that found that chunk in the index
reports it):

  test_chunk_btrees_deep.h5ad  B-tree nodes of at most 4 entries (istore_k = 2): 6 levels, read a level at a time
  test_chunk_btrees_wide.h5ad  B-tree nodes of up to 512 entries (istore_k = 256): one node of ~12 KB, more than
                               the 4 KB first read of a node, so it is read again in full

h5py doesn't expose H5Pset_istore_k, so it is called on h5py's own HDF5 library.
"""

import ctypes
import glob
import os

import h5py
import numpy as np

N_OBS, N_VAR, CHUNK = 300, 50, 8
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "data")


def hdf5_library():
    package = os.path.dirname(h5py.__file__)
    for pattern in (".dylibs/libhdf5.*dylib", "../h5py.libs/libhdf5-*.so*", "../h5py.libs/libhdf5.so*"):
        candidates = [path for path in glob.glob(os.path.join(package, pattern)) if "hl" not in os.path.basename(path)]
        if candidates:
            return ctypes.CDLL(candidates[0])
    raise RuntimeError("h5py's HDF5 library not found")


def create_file(path, istore_k):
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    if hdf5_library().H5Pset_istore_k(ctypes.c_int64(fcpl.id), ctypes.c_uint(istore_k)) < 0:
        raise RuntimeError("H5Pset_istore_k failed")
    fid = h5py.h5f.create(path.encode(), h5py.h5f.ACC_TRUNC, fcpl=fcpl)
    return h5py.File(fid)


def matrix():
    rng = np.random.default_rng(11)
    dense = (rng.random((N_OBS, N_VAR)) < 0.2) * rng.integers(1, 1000, (N_OBS, N_VAR))
    indptr = np.concatenate([[0], np.cumsum((dense != 0).sum(axis=1))]).astype(np.int64)
    rows, cols = np.nonzero(dense)
    return indptr, cols.astype(np.int32), dense[rows, cols].astype(np.float32)


def write_frame(f, name, n):
    g = f.create_group(name)
    g.attrs["encoding-type"] = "dataframe"
    g.attrs["encoding-version"] = "0.2.0"
    g.attrs["_index"] = "_index"
    g.attrs["column-order"] = np.array([], dtype=h5py.string_dtype())
    g.create_dataset("_index", data=np.array([f"{name}{i}" for i in range(n)], dtype=object), dtype=h5py.string_dtype())


def write_csr(parent, name, indptr, indices, data, fletcher32):
    g = parent.create_group(name)
    g.attrs["encoding-type"] = "csr_matrix"
    g.attrs["encoding-version"] = "0.1.0"
    g.attrs["shape"] = np.array([N_OBS, N_VAR])
    g.create_dataset("indptr", data=indptr, chunks=(16,), compression="gzip")
    # Written a chunk at a time, as a writer appending rows would, so that the B-tree splits as it grows
    for key, values in (("indices", indices), ("data", data)):
        d = g.create_dataset(
            key,
            shape=values.shape,
            dtype=values.dtype,
            chunks=(CHUNK,),
            compression="gzip",
            fletcher32=fletcher32 and key == "data",
        )
        for c in range(0, len(values), CHUNK):
            d[c : c + CHUNK] = values[c : c + CHUNK]
    return g


def main():
    indptr, indices, data = matrix()
    for name, istore_k in (("test_chunk_btrees_deep.h5ad", 2), ("test_chunk_btrees_wide.h5ad", 256)):
        path = os.path.join(OUT_DIR, name)
        with create_file(path, istore_k) as f:
            f.attrs["encoding-type"] = "anndata"
            f.attrs["encoding-version"] = "0.1.0"
            write_frame(f, "obs", N_OBS)
            write_frame(f, "var", N_VAR)
            write_csr(f, "X", indptr, indices, data, False)
            corrupt = write_csr(f.create_group("layers"), "corrupt", indptr, indices, data, True)
            last = corrupt["data"].id.get_num_chunks() - 1
            info = corrupt["data"].id.get_chunk_info(last)
        with open(path, "r+b") as f:
            f.seek(info.byte_offset + 4)
            byte = f.read(1)
            f.seek(info.byte_offset + 4)
            f.write(bytes([byte[0] ^ 0xFF]))
        print(
            f"wrote {name}: {len(data)} nonzeros, {last + 1} chunks per array, istore_k={istore_k}; "
            f"layers/corrupt: chunk at file offset {info.byte_offset} (elements from {info.chunk_offset[0]}) flipped"
        )


if __name__ == "__main__":
    main()
