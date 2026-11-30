"""Local per-Slurm-job progress; completion still requires output validation."""
import json
import logging
import os
from pathlib import Path
import tempfile


def report_progress(completed, total, *, start=0, span=100):
    configured = os.environ.get('HNDB_PIPELINE_PROGRESS_FILE', '')
    if not configured or total <= 0:
        return
    temporary = None
    try:
        path = Path(configured)
        value = min(99, max(0, int(start + span * completed / total)))
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent,
                                         prefix='.progress-', delete=False) as handle:
            temporary = handle.name
            json.dump({'progress': value}, handle)
        os.replace(temporary, path)
    except (OSError, ValueError, TypeError):
        logging.getLogger(__name__).warning('Cannot publish local processing progress')
    finally:
        if temporary and os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass


def read_progress(path):
    try:
        with open(path) as handle:
            payload = handle.read(1025)
        if len(payload) > 1024:
            return 0
        value = json.loads(payload)['progress']
        if type(value) is not int or not 0 <= value <= 99:
            return 0
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return 0
