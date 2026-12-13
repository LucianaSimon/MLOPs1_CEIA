"""Pruebas unitarias para la integración de subida de artefactos a MinIO / S3."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pipeline.s3 import S3Uploader


class TestS3Uploader(unittest.TestCase):

    def test_init_defaults(self):
        uploader = S3Uploader()
        self.assertIn("9000", uploader.endpoint_url)
        self.assertEqual(uploader.access_key, "minio")
        self.assertEqual(uploader.secret_key, "minio123")
        self.assertEqual(uploader.bucket_name, "models")

    def test_upload_non_existent_file(self):
        uploader = S3Uploader()
        res = uploader.upload_file("archivo_inexistente_12345.joblib")
        self.assertFalse(res)

    @patch("pipeline.s3.boto3")
    def test_upload_file_success(self, mock_boto3):
        mock_client = MagicMock()
        mock_boto3.client.return_value = mock_client

        uploader = S3Uploader(
            endpoint_url="http://localhost:9000",
            access_key="test_key",
            secret_key="test_secret",
            bucket_name="models",
        )

        with tempfile.NamedTemporaryFile(suffix=".joblib") as tmp:
            tmp_path = Path(tmp.name)
            res = uploader.upload_file(tmp_path)

            self.assertTrue(res)
            mock_client.head_bucket.assert_called_once_with(Bucket="models")
            mock_client.upload_file.assert_called_once_with(
                str(tmp_path), "models", tmp_path.name
            )


if __name__ == "__main__":
    unittest.main()
