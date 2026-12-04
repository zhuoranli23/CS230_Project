import h5py


def create_h5_dataset_for_sequence(h5, name, data, use_chunks=None):
    if use_chunks is None:
        use_chunks = False
    if use_chunks:
        chunk_shape = list(data.shape)
        chunk_shape[0] = 1
        h5.create_dataset(name, data=data, dtype=data.dtype, chunks=tuple(chunk_shape))
    else:
        h5.create_dataset(name, data=data, dtype=data.dtype)