"""Load paths from .env file. All scripts import from this module."""
import os


def _load_env():
    try:
        base = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base = os.getcwd()
    env_path = os.path.join(base, '.env')
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key not in os.environ:
                        os.environ[key] = value


_load_env()

try:
    _default_root = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _default_root = os.getcwd()
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', _default_root)
DATASET_DIR = os.path.join(PROJECT_ROOT, 'dataset')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
