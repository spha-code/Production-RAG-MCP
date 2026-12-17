# backend/storage.py - document object storage: local documents/ or S3/MinIO (Phase 1 · PR 8)
"""
Uploaded originals and their meta.json live in a small object namespace keyed by
`<document_id>/<filename>` (for example `8a70.../original.pdf`).

  STORAGE_BACKEND=local (default)  objects are plain files under documents/
  STORAGE_BACKEND=s3               objects live in an S3-compatible bucket
                                   (AWS S3, MinIO, ...); documents/ is then only
                                   a local cache for extraction/startup and S3 is
                                   the source of truth.

S3 settings:
  S3_BUCKET                 bucket name (required for s3)
  S3_ENDPOINT_URL           e.g. http://127.0.0.1:9000 for MinIO; empty = AWS S3
  S3_ACCESS_KEY_ID / S3_SECRET_ACCESS_KEY (or the standard AWS_* variables)
  S3_REGION                 default us-east-1
  S3_PREFIX                 key prefix inside the bucket, default "documents"
  S3_AUTO_CREATE_BUCKET     default true: create the bucket if it does not exist

Local paths and object keys are interchangeable: callers can pass
`documents/<id>/original.txt`, `<id>/original.txt` or any OS-specific variant;
the storage normalises them to `<id>/original.txt`. Secrets are never logged.
"""
import os
import shutil
import threading
from pathlib import Path

DOCUMENTS_DIR = "documents"
# Extensions restored/re-indexed on startup (same set the upload route accepts).
SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf", ".docx", ".csv", ".xlsx", ".pptx", ".html", ".htm")


class StorageError(RuntimeError):
    """Storage is misconfigured or unreachable (message is safe to show/log)."""


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _norm_key(root: str, value) -> str:
    """Turn a local documents path or an object key into a clean relative key."""
    text = str(value).replace("\\", "/")
    root = root.replace("\\", "/").strip("/")
    if text == root:
        return ""
    if text.startswith(root + "/"):
        text = text[len(root) + 1:]
    else:
        try:
            abs_root = (Path.cwd() / root).resolve()
            candidate = Path(value).resolve()
            if candidate == abs_root:
                return ""
            if candidate.is_relative_to(abs_root):
                text = candidate.relative_to(abs_root).as_posix()
        except Exception:
            pass
    text = text.lstrip("/")
    while text.startswith("./"):
        text = text[2:]
    if any(part == ".." for part in text.split("/")):
        raise StorageError("invalid storage key")
    return text


def _split_key(key: str) -> tuple[str, ...]:
    return tuple(part for part in key.split("/") if part not in ("", "."))


class LocalStorage:
    backend = "local"

    def __init__(self, root: str = DOCUMENTS_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, value) -> str:
        return _norm_key(str(self.root), value)

    def local_path(self, value) -> Path:
        key = self.key(value)
        return self.root.joinpath(*_split_key(key)) if key else self.root

    def describe(self) -> str:
        return f"Local ({self.root.as_posix()}/)"

    def write_bytes(self, value, data: bytes) -> Path:
        path = self.local_path(value)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def write_text(self, value, text: str) -> Path:
        path = self.local_path(value)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def read_bytes(self, value) -> bytes:
        return self.local_path(value).read_bytes()

    def read_text(self, value) -> str | None:
        path = self.local_path(value)
        return path.read_text(encoding="utf-8") if path.exists() else None

    def exists(self, value) -> bool:
        return self.local_path(value).exists()

    def materialize(self, value) -> Path:
        return self.local_path(value)

    def delete(self, value) -> None:
        path = self.local_path(value)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink(missing_ok=True)

    def delete_prefix(self, prefix) -> None:
        self.delete(prefix)

    def list_files(self, doc_id: str) -> list[str]:
        folder = self.local_path(doc_id)
        if not folder.is_dir():
            return []
        return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())

    def list_documents(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())


class S3Storage:
    backend = "s3"

    def __init__(self, bucket: str, endpoint_url: str = "", access_key: str = "", secret_key: str = "",
                 region: str = "us-east-1", prefix: str = "documents", auto_create: bool = True,
                 cache_dir: str = DOCUMENTS_DIR, client=None):
        if not bucket and client is None:
            raise StorageError("S3_BUCKET is required when STORAGE_BACKEND=s3")
        self.bucket = bucket
        self.endpoint_url = (endpoint_url or "").rstrip("/")
        self.region = region or "us-east-1"
        self.prefix = (prefix or "").strip("/")
        self.auto_create = auto_create
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fresh: set[str] = set()             # keys written/cached by this process
        if client is not None:
            self.client = client
        else:
            try:
                import boto3
                from botocore.config import Config
            except ImportError as exc:            # pragma: no cover - declared dependency
                raise StorageError("boto3 is not installed (needed for STORAGE_BACKEND=s3)") from exc
            kwargs = {"region_name": self.region,
                      "aws_access_key_id": access_key or None,
                      "aws_secret_access_key": secret_key or None}
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
                kwargs["config"] = Config(signature_version="s3v4", s3={"addressing_style": "path"},
                                          retries={"max_attempts": 3, "mode": "standard"})
            self.client = boto3.client("s3", **kwargs)
            try:
                self._ensure_bucket()
            except StorageError:
                raise
            except Exception as exc:
                where = self.endpoint_url or "AWS S3"
                raise StorageError(f"cannot reach S3 endpoint {where}: {type(exc).__name__}") from exc

    def _ensure_bucket(self) -> None:
        from botocore.exceptions import ClientError
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError as exc:
            response = exc.response or {}
            status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
            code = str((response.get("Error") or {}).get("Code") or "")
            if status == 404 or code in ("404", "NoSuchBucket", "NotFound"):
                if not self.auto_create:
                    raise StorageError(f"S3 bucket {self.bucket!r} does not exist "
                                       "(create it or set S3_AUTO_CREATE_BUCKET=true)") from exc
                kwargs = {"Bucket": self.bucket}
                if self.region != "us-east-1":
                    kwargs["CreateBucketConfiguration"] = {"LocationConstraint": self.region}
                try:
                    self.client.create_bucket(**kwargs)
                except ClientError as create_exc:
                    create_code = str(((create_exc.response or {}).get("Error") or {}).get("Code") or "")
                    if create_code not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                        raise StorageError(f"cannot create S3 bucket {self.bucket!r}: {create_code}") from create_exc
            else:
                raise StorageError(f"cannot access S3 bucket {self.bucket!r}: {code or status}") from exc

    def key(self, value) -> str:
        return _norm_key(str(self.root), value)

    def _object_key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def _prefix_key(self, prefix: str) -> str:
        base = self.prefix + "/" if self.prefix else ""
        return base + prefix if prefix else base

    def local_path(self, value) -> Path:
        key = self.key(value)
        return self.root.joinpath(*_split_key(key)) if key else self.root

    def describe(self) -> str:
        where = self.endpoint_url or "AWS S3"
        return f"S3 (bucket={self.bucket}, endpoint={where}, prefix={self.prefix or '-'})"

    def _cache_write(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def _put(self, key: str, data: bytes) -> Path:
        self.client.put_object(Bucket=self.bucket, Key=self._object_key(key), Body=data)
        path = self.local_path(key)
        self._cache_write(path, data)
        with self._lock:
            self._fresh.add(key)
        return path

    def write_bytes(self, value, data: bytes) -> Path:
        return self._put(self.key(value), data)

    def write_text(self, value, text: str) -> Path:
        return self._put(self.key(value), text.encode("utf-8"))

    @staticmethod
    def _is_missing(exc) -> bool:
        response = getattr(exc, "response", None) or {}
        status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
        code = str((response.get("Error") or {}).get("Code") or "")
        return status == 404 or code in ("404", "NoSuchKey", "NotFound")

    def _get(self, key: str) -> bytes:
        from botocore.exceptions import ClientError
        try:
            obj = self.client.get_object(Bucket=self.bucket, Key=self._object_key(key))
            return obj["Body"].read()
        except ClientError as exc:
            if self._is_missing(exc):
                raise FileNotFoundError(key) from exc
            raise

    def read_bytes(self, value) -> bytes:
        return self._get(self.key(value))

    def read_text(self, value) -> str | None:
        try:
            return self._get(self.key(value)).decode("utf-8")
        except FileNotFoundError:
            return None

    def exists(self, value) -> bool:
        from botocore.exceptions import ClientError
        key = self.key(value)
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._object_key(key))
            return True
        except ClientError as exc:
            if self._is_missing(exc):
                return False
            raise

    def materialize(self, value) -> Path:
        """Local path for extraction: use this process's cache if it wrote the
        object, otherwise download the current object from S3 (S3 is the source
        of truth across restarts/instances)."""
        key = self.key(value)
        path = self.local_path(key)
        with self._lock:
            fresh = key in self._fresh
        if fresh and path.exists():
            return path
        data = self._get(key)
        self._cache_write(path, data)
        with self._lock:
            self._fresh.add(key)
        return path

    def delete(self, value) -> None:
        key = self.key(value)
        self.client.delete_object(Bucket=self.bucket, Key=self._object_key(key))
        path = self.local_path(key)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink(missing_ok=True)
        with self._lock:
            self._fresh.discard(key)

    def delete_prefix(self, prefix) -> None:
        key_prefix = self.key(prefix).rstrip("/")
        full = self._prefix_key(key_prefix + "/" if key_prefix else "")
        if full:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=full):
                keys = [obj["Key"] for obj in page.get("Contents", [])]
                for start in range(0, len(keys), 1000):
                    batch = keys[start:start + 1000]
                    if batch:
                        self.client.delete_objects(Bucket=self.bucket,
                                                   Delete={"Objects": [{"Key": k} for k in batch], "Quiet": True})
        path = self.local_path(key_prefix)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink(missing_ok=True)
        with self._lock:
            self._fresh = {k for k in self._fresh if not k.startswith(key_prefix + "/") and k != key_prefix}

    def _list_relative(self, key_prefix: str) -> list[str]:
        paginator = self.client.get_paginator("list_objects_v2")
        out = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=key_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/"):
                    continue
                out.append(key[len(key_prefix):])
        return out

    def list_files(self, doc_id: str) -> list[str]:
        doc = self.key(doc_id).strip("/")
        if not doc:
            return []
        base = self._prefix_key(doc + "/")
        return sorted(name for name in self._list_relative(base) if name)

    def list_documents(self) -> list[str]:
        base = self._prefix_key("")
        ids = set()
        for name in self._list_relative(base):
            first = name.split("/", 1)[0]
            if first:
                ids.add(first)
        return sorted(ids)


_storages: dict[tuple, object] = {}
_storages_lock = threading.Lock()


def _config() -> tuple:
    backend = (os.getenv("STORAGE_BACKEND") or "local").strip().lower() or "local"
    if backend in ("minio", "object", "object-storage"):
        backend = "s3"
    if backend not in ("local", "s3"):
        raise StorageError("STORAGE_BACKEND must be 'local' or 's3'")
    if backend == "local":
        return ("local",)
    return (
        "s3",
        (os.getenv("S3_BUCKET") or "").strip(),
        (os.getenv("S3_ENDPOINT_URL") or "").strip().rstrip("/"),
        (os.getenv("S3_PREFIX") or "documents").strip().strip("/"),
        (os.getenv("S3_REGION") or "us-east-1").strip(),
        _env_bool("S3_AUTO_CREATE_BUCKET", True),
        (os.getenv("S3_ACCESS_KEY_ID") or "").strip(),
        (os.getenv("S3_SECRET_ACCESS_KEY") or "").strip(),
    )


def get_storage():
    """The configured storage backend (cached per configuration)."""
    cfg = _config()
    with _storages_lock:
        if cfg not in _storages:
            if cfg[0] == "local":
                _storages[cfg] = LocalStorage()
            else:
                _, bucket, endpoint, prefix, region, auto_create, access_key, secret_key = cfg
                _storages[cfg] = S3Storage(
                    bucket=bucket, endpoint_url=endpoint, access_key=access_key,
                    secret_key=secret_key, region=region, prefix=prefix,
                    auto_create=auto_create)
        return _storages[cfg]


def reset_storage() -> None:
    """Forget cached backends (tests switch env/config between cases)."""
    with _storages_lock:
        _storages.clear()
