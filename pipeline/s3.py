"""Módulo para subir artefactos del pipeline a MinIO / S3."""

import os
from pathlib import Path

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False
    BotoCoreError = Exception
    ClientError = Exception


class S3Uploader:
    """Cliente para subir artefactos a un bucket de MinIO/S3.

    Configuración por variables de entorno:
    - MINIO_ENDPOINT / S3_ENDPOINT_URL (por defecto http://s3:9000)
    - MINIO_ACCESS_KEY / AWS_ACCESS_KEY_ID (por defecto minio)
    - MINIO_SECRET_KEY / AWS_SECRET_ACCESS_KEY (por defecto minio123)
    - MINIO_BUCKET / S3_BUCKET (por defecto models)
    """

    def __init__(
        self,
        endpoint_url: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        bucket_name: str | None = None,
    ):
        self.endpoint_url = (
            endpoint_url
            or os.environ.get("MINIO_ENDPOINT")
            or os.environ.get("S3_ENDPOINT_URL")
            or "http://s3:9000"
        )
        self.access_key = (
            access_key
            or os.environ.get("MINIO_ACCESS_KEY")
            or os.environ.get("AWS_ACCESS_KEY_ID")
            or "minio"
        )
        self.secret_key = (
            secret_key
            or os.environ.get("MINIO_SECRET_KEY")
            or os.environ.get("AWS_SECRET_ACCESS_KEY")
            or "minio123"
        )
        self.bucket_name = (
            bucket_name
            or os.environ.get("MINIO_BUCKET")
            or os.environ.get("S3_BUCKET")
            or "models"
        )

        self._client = None

    @property
    def client(self):
        if not BOTO3_AVAILABLE:
            raise RuntimeError("boto3 no está instalado en el entorno.")
        if self._client is None:
            self._client = boto3.client(
                "s3",
                endpoint_url=self.endpoint_url,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
            )
        return self._client

    def ensure_bucket_exists(self) -> None:
        """Asegura que el bucket de destino exista en el servidor S3/MinIO."""
        try:
            self.client.head_bucket(Bucket=self.bucket_name)
        except ClientError as e:
            error_code = str(e.response.get("Error", {}).get("Code", ""))
            if error_code in ("404", "NoSuchBucket", "NotFound"):
                self.client.create_bucket(Bucket=self.bucket_name)
            else:
                raise

    def upload_file(self, file_path: Path | str, object_name: str | None = None) -> bool:
        """Sube un archivo local al bucket de MinIO.

        Devuelve True si la subida fue exitosa, False en caso contrario.
        """
        if not BOTO3_AVAILABLE:
            print(f"[MinIO] boto3 no está instalado; omitiendo la subida de {file_path}")
            return False

        path = Path(file_path)
        if not path.is_file():
            print(f"[MinIO] El archivo especificado no existe: {path}")
            return False

        key = object_name or path.name

        try:
            self.ensure_bucket_exists()
            self.client.upload_file(str(path), self.bucket_name, key)
            print(f"[MinIO] Artefacto {path.name} subido exitosamente a s3://{self.bucket_name}/{key}")
            return True
        except (BotoCoreError, ClientError, Exception) as e:
            print(f"[MinIO] Error al subir {path.name} a s3://{self.bucket_name}/{key}: {e}")
            return False
