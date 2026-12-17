################################################################################
#                                BenchmarkRunner                               #
#                                                                              #
# This work by skforecast team is licensed under the BSD 3-Clause License      #
################################################################################


import time
import platform
import os
import hashlib
import inspect
from importlib.metadata import PackageNotFoundError, version
import psutil
import sklearn
import numpy as np
import pandas as pd
import lightgbm
import skforecast


RESULTS_FILENAME = 'benchmark.csv'

# Columns that hold text: they are read as text whatever their values look
# like. The type of the other columns is the one pandas infers, so a new text
# column has to be added here (a version such as '2.10' would be read as 2.1).
TEXT_COLUMNS = [
    'run_id', 'forecaster_name', 'estimator_name', 'function_name',
    'function_hash', 'method_name', 'python_version', 'skforecast_version',
    'numpy_version', 'pandas_version', 'sklearn_version', 'lightgbm_version',
    'platform', 'processor', 'cpu_model', 'pyarrow_version'
]
DATETIME_FORMAT = '%Y-%m-%d %H:%M:%S.%f'
NA_REP = 'NaN'

# Before pandas 3.1, `float_precision='round_trip'` is needed to read the
# floats exactly as they were written. Since 3.1 that is the default and the
# argument is deprecated.
FLOAT_KWARGS = (
    {'float_precision': 'round_trip'}
    if tuple(int(part) for part in pd.__version__.split('.')[:2]) < (3, 1)
    else {}
)


def read_results(result_file):
    """
    Read the results file (CSV) into a pandas DataFrame.

    A missing value is stored as 'NaN'. An empty field is an empty string, not
    a missing value (`platform.processor()` returns '' on Linux).
    """
    return pd.read_csv(
        result_file,
        dtype={col: str for col in TEXT_COLUMNS},
        parse_dates=['datetime'],
        date_format=DATETIME_FORMAT,
        keep_default_na=False,
        na_values=[NA_REP],
        encoding='utf-8',
        **FLOAT_KWARGS,
    )


def write_results(df, result_file):
    """
    Write the results to a CSV file.

    The format is fixed (missing values, dates, line endings) so that reading
    a file with `read_results` and writing it again gives the same bytes, on
    any platform and with pandas 2 or 3: a new benchmark only adds a line.
    """
    df.to_csv(
        result_file,
        index=False,
        na_rep=NA_REP,
        date_format=DATETIME_FORMAT,
        lineterminator='\n',
        encoding='utf-8',
    )


class BenchmarkRunner:
    """"
    Class to run benchmarks on skforecast forecasters and save the results.
    """
    def __init__(self, output_dir="./benchmarks", repeat=10, warmup=0, run_id=None):

        self.results_filename = RESULTS_FILENAME
        self.output_dir = output_dir
        self.repeat = repeat
        self.warmup = warmup
        self.run_id = run_id
        self._system_info_cache = None

        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def get_pyarrow_version():
        """
        Version of pyarrow, or 'not installed'. With pandas 3, the text columns
        and indexes are stored with pyarrow only when it is installed, which
        changes the timings. A missing value in the results file means that the
        row was measured before this column was added.
        """
        try:
            return version('pyarrow')
        except PackageNotFoundError:
            return 'not installed'

    @staticmethod
    def get_cpu_model():
        """
        Best-effort CPU model name. On Linux, `platform.processor()` only
        reports the architecture (e.g. 'x86_64'), which is identical across
        GitHub-hosted runners regardless of the underlying physical host.
        Reading `/proc/cpuinfo` exposes the actual CPU model, which does vary
        host-to-host, useful to confirm benchmark repetitions landed on
        different machines. Falls back to `platform.processor()` elsewhere.
        """
        if platform.system() == 'Linux':
            try:
                with open('/proc/cpuinfo') as f:
                    for line in f:
                        if line.startswith('model name'):
                            return line.split(':', 1)[1].strip()
            except OSError:
                pass
        return platform.processor()

    def get_system_info(self):
        """
        Collect system and package version information (cached except datetime).
        """
        if self._system_info_cache is None:
            self._system_info_cache = {
                'python_version': platform.python_version(),
                'skforecast_version': skforecast.__version__,
                'numpy_version': np.__version__,
                'pandas_version': pd.__version__,
                'sklearn_version': sklearn.__version__,
                'lightgbm_version': lightgbm.__version__,
                'platform': platform.platform(),
                'processor': platform.processor(),
                'cpu_model': BenchmarkRunner.get_cpu_model(),
                'cpu_count': psutil.cpu_count(logical=True),
                'memory_gb': round(psutil.virtual_memory().total / 1e9, 2),
                'pyarrow_version': BenchmarkRunner.get_pyarrow_version(),
            }
        return {
            'datetime': pd.Timestamp.now(),
            **self._system_info_cache
        }

    def hash_function_code(self, func):
        """
        Generate MD5 hash of a function's source code.
        """
        src = inspect.getsource(func)
        return hashlib.md5(src.encode()).hexdigest()

    def time_function(self, func, *args, **kwargs):
        """
        Measure execution time of a function over multiple runs.

        To reduce measurement noise on shared/virtualized CI runners:
        - ``warmup`` calls are executed first and their time is discarded. This
          removes the systematic cost of the cold first call (memory allocator,
          numpy SIMD dispatch, cache warm-up).
        - Before computing the statistics, the maximum observation is trimmed to
          drop the sporadic spike caused by a noisy neighbor. Only the maximum is
          removed because measurement noise on shared runners is one-sided (it can
          only make a call slower), so the minimum is the cleanest sample and must
          be kept. Trimming is only applied when at least 10 timings are available,
          so low-repeat benchmarks keep all their samples.
        """
        times = []
        try:
            for _ in range(self.warmup):
                func(*args, **kwargs)

            for _ in range(self.repeat):
                start = time.perf_counter()
                func(*args, **kwargs)
                end = time.perf_counter()
                times.append(end - start)

            # Trim the single maximum to reduce the impact of one-sided outliers,
            # only when there are enough samples for the trim to be safe.
            if len(times) >= 10:
                times = sorted(times)[:-1]

            return {
                'avg_time': np.mean(times),
                'median_time': np.median(times),
                'p95_time': np.percentile(times, 95),
                'std_time': np.std(times),
                'n_repeats': len(times)
            }
        except Exception as e:
            print(f"::warning::Benchmark FAILED - {func.__name__}: {e}")
            return {
                'avg_time': np.nan,
                'median_time': np.nan,
                'p95_time': np.nan,
                'std_time': np.nan,
                'n_repeats': np.nan
            }

    def benchmark(self, func, forecaster=None, allow_repeated_execution=True, *args, **kwargs):
        """
        Benchmark a function by measuring its execution time and saving the results to a file.
        """
        forecaster_name = type(forecaster).__name__ if forecaster else np.nan
        if forecaster_name == 'ForecasterRnn':
            estimator_name = forecaster.estimator.name if forecaster else np.nan
        elif forecaster_name == 'ForecasterStats':
            estimator_name = forecaster.estimator_ids[0] if forecaster else np.nan
        else:
            estimator_name = type(forecaster.estimator).__name__ if forecaster else np.nan
        
        timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        func_name = func.__name__
        hash_code = self.hash_function_code(func)
        method_name = func_name.replace(f'{forecaster_name}_', '') 
        system_info = self.get_system_info()

        print(f"[{timestamp}] Benchmarking function: {func_name}", flush=True)
        timing = self.time_function(func, forecaster, *args, **kwargs)

        entry = {
            'run_id': self.run_id,
            'forecaster_name': forecaster_name,
            'estimator_name': estimator_name,
            'function_name': func_name,
            'function_hash': hash_code,
            'method_name': method_name,
            'run_time_avg': timing['avg_time'],
            'run_time_median': timing['median_time'],
            'run_time_p95': timing['p95_time'],
            'run_time_std': timing['std_time'],
            'n_repeats': timing['n_repeats'],
            **system_info
        }

        result_file = os.path.join(self.output_dir, self.results_filename)
        df_new = pd.DataFrame([entry])
        if os.path.exists(result_file):
            df_existing = read_results(result_file)
            if not allow_repeated_execution:
                cols_to_ignore = [
                    'run_time_avg', 'run_time_median', 'run_time_p95', 
                    'run_time_std', 'n_repeats', 'datetime'
                ]
                mask = (
                    df_existing
                    .drop(columns = cols_to_ignore)
                    .eq(df_new.drop(columns = cols_to_ignore).loc[0, :])
                    .all(axis=1)
                )
                if mask.any():
                    print(
                        f"::notice::Benchmark skipped: identical entry already exists in {result_file}"
                    )
                    return df_existing
            
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            write_results(df_combined, result_file)
            print(f"Appended new benchmark entry to existing file: {result_file}")

            return df_combined
        
        else:
            write_results(df_new, result_file)
            print(f"Created new benchmark file: {result_file}")

            return df_new
