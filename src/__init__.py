import os

# Pin BLAS/OMP thread pools to 1 before numpy is imported anywhere in the package.
# The SDR stage runs one worker process per core; letting each process spawn its own
# BLAS thread pool causes severe oversubscription (measured 0.66-0.79x scaling).
for _thread_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")
