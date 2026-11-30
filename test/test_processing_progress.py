import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from crop_metadata_validation import validated_cell_ids
from processing_progress import read_progress, report_progress


class ProcessingProgressTests(unittest.TestCase):
    def test_actual_work_progress_reserves_completion_for_worker_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'progress_42.json'
            with patch.dict(os.environ, {'HNDB_PIPELINE_PROGRESS_FILE': str(target)}):
                report_progress(52, 158)
                self.assertEqual(read_progress(target), 32)
                report_progress(158, 158)
                self.assertEqual(read_progress(target), 99)
            self.assertEqual(list(Path(directory).glob('.progress-*')), [])

    def test_two_pass_conversion_progress_does_not_restart_at_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'progress_42.json'
            with patch.dict(os.environ, {'HNDB_PIPELINE_PROGRESS_FILE': str(target)}):
                report_progress(100, 100, span=50)
                self.assertEqual(read_progress(target), 50)
                report_progress(20, 100, start=50, span=50)
                self.assertEqual(read_progress(target), 60)

    def test_missing_or_damaged_progress_does_not_invent_a_percentage(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'progress_42.json'
            self.assertEqual(read_progress(target), 0)
            for payload in ('{', '{"progress":true}', '{"progress":100}', 'x'*1025):
                target.write_text(payload)
                self.assertEqual(read_progress(target), 0)

    def test_missing_progress_directory_does_not_fail_image_processing(self):
        with patch.dict(os.environ, {'HNDB_PIPELINE_PROGRESS_FILE': '/nonexistent/42.json'}):
            report_progress(1, 2)

    def test_crop_rejects_ambiguous_csv_apo_mapping(self):
        self.assertEqual(validated_cell_ids([180735,180736], 2), [180735,180736])
        for ids, count in [([],0), ([1,2],1), ([1,1],2), ([2,1],2),
                           ([1,3],2), ([0],1), ([1.5],1), (['NaN'],1)]:
            with self.subTest(ids=ids,count=count), self.assertRaises(ValueError):
                validated_cell_ids(ids,count)
