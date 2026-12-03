#!/usr/bin/env python3
"""
Create test files for reading X's data and indices past HDF5 (src/h5_chunk_reader.cpp): one CSR matrix per
storage variant, as layers, all holding the same matrix.

test_storage_variants.h5ad: n_obs=300, n_vars=50, ~3,000 nonzeros; X and these layers (chunks of 64 elements,
so that reads start and end inside chunks):

  gzip_shuffle    data float32, indices int32: gzip + shuffle (anndata's default filters are gzip alone)
  fletcher32      data float64, indices int64: shuffle + gzip + Fletcher-32 checksums
  lzf             data float32, indices int32: LZF (h5py's filter 32000)
  contiguous      no chunks, no filters
  uint16          data uint16, indices int64: gzip
  missing_chunks  data chunks 1, 3 and 5 never written: they read as zeros
  big_endian      data >f4 (read through HDF5)
  scale_offset    data int32 with the scale-offset filter (read through HDF5)
  fill_value      data with fill value 7 and chunks never written (read through HDF5, which fills them with 7)

test_corrupt_chunk.h5ad: X with Fletcher-32 checksums, and one byte of its data's second chunk flipped.
"""

import os

import h5py
import numpy as np

N_OBS, N_VAR, CHUNK = 300, 50, 64
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "data")


def matrix():
    rng = np.random.default_rng(7)
    dense = (rng.random((N_OBS, N_VAR)) < 0.2) * rng.integers(1, 1000, (N_OBS, N_VAR))
    indptr = np.concatenate([[0], np.cumsum((dense != 0).sum(axis=1))]).astype(np.int64)
    rows, cols = np.nonzero(dense)
    return indptr, cols, dense[rows, cols]


def write_frame(f, name, n):
    g = f.create_group(name)
    g.attrs["encoding-type"] = "dataframe"
    g.attrs["encoding-version"] = "0.2.0"
    g.attrs["_index"] = "_index"
    g.attrs["column-order"] = np.array([], dtype=h5py.string_dtype())
    g.create_dataset("_index", data=np.array([f"{name}{i}" for i in range(n)], dtype=object), dtype=h5py.string_dtype())


def write_csr(parent, name, indptr, indices, data, indices_kw, data_kw):
    g = parent.create_group(name)
    g.attrs["encoding-type"] = "csr_matrix"
    g.attrs["encoding-version"] = "0.1.0"
    g.attrs["shape"] = np.array([N_OBS, N_VAR])
    g.create_dataset("indptr", data=indptr)
    g.create_dataset("indices", data=indices, **indices_kw)
    g.create_dataset("data", data=data, **data_kw)
    return g


def unwritten_chunks(group, values, fill):
    """Recreates group/data with chunks 1, 3 and 5 never written"""
    del group["data"]
    d = group.create_dataset(
        "data", shape=values.shape, dtype=values.dtype, chunks=(CHUNK,), compression="gzip", fillvalue=fill
    )
    for c in range(0, len(values), CHUNK):
        if (c // CHUNK) not in (1, 3, 5):
            d[c : c + CHUNK] = values[c : c + CHUNK]


def main():
    indptr, indices, values = matrix()
    chunked = dict(chunks=(CHUNK,))
    gz = dict(chunked, compression="gzip", compression_opts=4)
    with h5py.File(os.path.join(OUT_DIR, "test_storage_variants.h5ad"), "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"
        write_frame(f, "obs", N_OBS)
        write_frame(f, "var", N_VAR)
        write_csr(f, "X", indptr, indices.astype(np.int32), values.astype(np.float32), gz, gz)
        layers = f.create_group("layers")
        layers.attrs["encoding-type"] = "dict"
        layers.attrs["encoding-version"] = "0.1.0"
        shuffled = dict(gz, shuffle=True)
        write_csr(
            layers, "gzip_shuffle", indptr, indices.astype(np.int32), values.astype(np.float32), shuffled, shuffled
        )
        checked = dict(shuffled, fletcher32=True)
        write_csr(layers, "fletcher32", indptr, indices.astype(np.int64), values.astype(np.float64), checked, checked)
        lzf = dict(chunked, compression="lzf")
        write_csr(layers, "lzf", indptr, indices.astype(np.int32), values.astype(np.float32), lzf, lzf)
        write_csr(layers, "contiguous", indptr, indices.astype(np.int32), values.astype(np.float32), {}, {})
        write_csr(layers, "uint16", indptr, indices.astype(np.int64), values.astype(np.uint16), gz, gz)
        g = write_csr(layers, "missing_chunks", indptr, indices.astype(np.int32), values.astype(np.float32), gz, gz)
        unwritten_chunks(g, values.astype(np.float32), 0)
        write_csr(layers, "big_endian", indptr, indices.astype(np.int32), values.astype(">f4"), gz, gz)
        write_csr(
            layers,
            "scale_offset",
            indptr,
            indices.astype(np.int32),
            values.astype(np.int32),
            gz,
            dict(chunked, scaleoffset=0),
        )
        g = write_csr(layers, "fill_value", indptr, indices.astype(np.int32), values.astype(np.float32), gz, gz)
        unwritten_chunks(g, values.astype(np.float32), 7)

    path = os.path.join(OUT_DIR, "test_corrupt_chunk.h5ad")
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"
        write_frame(f, "obs", N_OBS)
        write_frame(f, "var", N_VAR)
        g = write_csr(
            f, "X", indptr, indices.astype(np.int32), values.astype(np.float32), gz, dict(gz, fletcher32=True)
        )
        offset = g["data"].id.get_chunk_info(1).byte_offset
    with open(path, "r+b") as f:
        f.seek(offset + 10)
        byte = f.read(1)
        f.seek(offset + 10)
        f.write(bytes([byte[0] ^ 0xFF]))
    print("wrote test_storage_variants.h5ad and test_corrupt_chunk.h5ad")


if __name__ == "__main__":
    main()
