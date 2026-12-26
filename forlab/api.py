"""Small Main-track client for the endpoints in docs/refs/docs_main_api.md.

The portal selects the current round. An optional round_id checks its number
against /me before proceeding. It is never sent as an undocumented parameter.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import stat
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit

from forlab import __version__
from forlab.audit import audit_summary, audit_zip
from forlab.pack import MAX_ARCHIVE_BYTES

BASE_URL = "https://frontieror-challenge.com/api/v1"
TOKEN_ENV = "FRONTIEROR_API_TOKEN"
FALLBACK_TOKEN_ENV = "FRONTIEROR_TOKEN"


class ApiError(RuntimeError):
    """A configuration, transport or portal error safe to display."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def redact(text: str) -> str:
    """Remove configured credentials from diagnostics, including offline solver errors."""
    tokens = [os.environ.get(key, "").strip() for key in (TOKEN_ENV, FALLBACK_TOKEN_ENV)]
    for token in sorted(filter(None, tokens), key=len, reverse=True):
        text = text.replace(token, "[redacted]")
    return text


def _token() -> str:
    for key in (TOKEN_ENV, FALLBACK_TOKEN_ENV):
        token = os.environ.get(key, "").strip()
        if token:
            if not token.isascii() or not token.isprintable() or " " in token:
                raise ApiError(f"Invalid {key} value.")
            return token
    raise ApiError(f"Set {TOKEN_ENV} or {FALLBACK_TOKEN_ENV} to your FrontierOR API token.")


def _http_error(exc: HTTPError, token: str) -> ApiError:
    message = f"FrontierOR HTTP {exc.code}"
    try:
        with exc:
            data = json.loads(exc.read())
        if isinstance(data, dict) and isinstance(data.get("error"), str):
            message += ": " + data["error"].replace(token, "[redacted]")
    except (OSError, HTTPException, ValueError, RecursionError):
        pass  # Never echo arbitrary server output, headers or transport exceptions.
    return ApiError(message, exc.code)


def _multipart(archive: bytes, docker_image: str, requirements: str | None) -> tuple[bytes, str]:
    boundary = secrets.token_hex(24)
    parts = []
    fields = {"docker_image": docker_image}
    if requirements:
        fields["requirements"] = requirements
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="submission.zip"\r\n'
            "Content-Type: application/zip\r\n\r\n"
        ).encode()
    )
    parts.extend((archive, f"\r\n--{boundary}--\r\n".encode()))
    body = b"".join(parts)
    if len(body) > MAX_ARCHIVE_BYTES:
        raise ApiError("Submission exceeds the 4 MB limit including multipart fields.")
    return body, f"multipart/form-data; boundary={boundary}"


def _safe_name(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ApiError("Unexpected problem or instance name from FrontierOR.")
    return value


def _extract_checker(data: bytes, folder: Path) -> None:
    # The folder is fresh. Only create regular files and directories beneath it.
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for info in archive.infolist():
                name = info.filename
                if (
                    "\\" in name
                    or ":" in name
                    or name.startswith("/")
                    or ".." in name.split("/")
                    or stat.S_ISLNK(info.external_attr >> 16)
                ):
                    raise ApiError("Unsafe path in checker archive.")
                if info.is_dir():
                    continue
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
    except zipfile.BadZipFile:
        raise ApiError("Invalid checker archive.") from None
    if not (folder / "feasibility_check.py").is_file():
        raise ApiError("Checker archive is missing feasibility_check.py.")


class FrontierORClient:
    """Read FRONTIEROR_API_TOKEN, falling back to FRONTIEROR_TOKEN, at request time."""

    def __init__(self, *, timeout: float = 60):
        self.timeout = timeout

    def _request(
        self, path: str, expected: type = dict, *, body: bytes | None = None, content_type: str | None = None
    ) -> Any:
        token = _token()
        req = urllib.request.Request(BASE_URL + path, data=body, headers={"User-Agent": f"forlab/{__version__}"})
        # urllib copies ordinary headers across redirects, including to other hosts.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
        if content_type:
            req.add_header("Content-Type", content_type)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read()
        except HTTPError as exc:
            error = _http_error(exc, token)
        except Exception:
            # Transport errors can contain request headers. Do not propagate their text.
            error = ApiError("Could not reach FrontierOR.")
        else:
            if expected is bytes:
                return raw
            return self._decode_json(raw, expected, token)
        # Raise outside the handler so even the exception context cannot echo credentials.
        raise error

    @staticmethod
    def _decode_json(raw: bytes, expected: type, token: str) -> dict | list[dict]:
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            raise ApiError("Invalid JSON from FrontierOR.") from None
        if expected is list:
            if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
                raise ApiError("Expected a list of objects from FrontierOR.")
        elif not isinstance(data, dict):
            raise ApiError("Expected a JSON object from FrontierOR.")
        # Never print or save a credential reflected in an otherwise successful response.
        if json.dumps(token)[1:-1] in json.dumps(data, ensure_ascii=False):
            raise ApiError("FrontierOR returned a credential in its response.")
        return data

    def me(self) -> dict:
        return self._request("/me")

    def _check_round(self, round_id: str | int) -> dict:
        account = self.me()
        current = account.get("round")
        if not isinstance(current, dict) or "number" not in current or str(current["number"]) != str(round_id):
            raise ApiError("Requested round does not match the current FrontierOR round.")
        return account

    def pull_round(self, round_id: str | int | None = None, dest: Path | str | None = None) -> Path | dict:
        """Return detailed problem metadata, or download a starter-kit problems directory."""
        if round_id is not None:
            self._check_round(round_id)
        problems = self._request("/problems?details=1", list)
        if dest is None:
            return {"problems": problems}
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()):
            raise ApiError("Use an empty destination for a round download.")
        with TemporaryDirectory(dir=dest, prefix=".pull-") as staging:
            for problem in problems:
                self._download_problem(problem, Path(staging))
            for folder in Path(staging).iterdir():
                folder.rename(dest / folder.name)
        return dest

    def _download_problem(self, problem: dict, root: Path) -> None:
        slug = _safe_name(problem.get("slug"))
        folder = root / slug
        instances = folder / "instances"
        instances.mkdir(parents=True)
        checker = folder / "checker"
        if problem.get("checker_archive") or problem.get("checker"):
            checker.mkdir()
            if problem.get("checker_archive"):
                _extract_checker(self._request(f"/problems/{slug}/checker", bytes), checker)
            elif isinstance(problem["checker"], str):
                (checker / "feasibility_check.py").write_text(problem["checker"], encoding="utf-8")
            else:
                raise ApiError("Invalid checker source from FrontierOR.")
        meta = {**problem, "checker": "checker/feasibility_check.py" if checker.exists() else None}
        for key in ("instance_schema", "solution_schema", "solution_json_schema"):
            if key in meta and not isinstance(meta[key], str):
                meta[key] = json.dumps(meta[key], indent=2, ensure_ascii=False)
        (folder / "problem.json").write_text(json.dumps(meta, indent=2))
        index = self._request(f"/problems/{slug}/instances", list)
        for item in index:
            name = _safe_name(item.get("name"))
            instance_id = _safe_name(item.get("id"))
            item["file"] = f"{name}.json"
            # Some checkers use the SHA-256 of the exact downloaded bytes.
            with (instances / item["file"]).open("xb") as output:
                output.write(self._request(f"/problems/{slug}/instances/{instance_id}", bytes))
        with (instances / "index.json").open("x") as output:
            json.dump(index, output, indent=2)

    def submit(
        self,
        zip_path: Path | str,
        round_id: str | int | None = None,
        *,
        docker_image: str = "python-3.12",
        requirements: str | None = None,
        acknowledge_missing: bool = False,
        dry_run: bool = False,
    ) -> dict:
        """Audit before any request. Dry runs are local and cannot check the live round or quota."""
        _token()
        report = audit_zip(zip_path)
        if not report["passed"]:
            raise ValueError(redact(audit_summary(report)))
        with Path(zip_path).open("rb") as archive:
            data = archive.read(MAX_ARCHIVE_BYTES + 1)
        if hashlib.sha256(data).hexdigest() != report["sha256"]:
            raise ValueError("Submission archive changed after audit")
        body, content_type = _multipart(data, docker_image, requirements)
        path = "/main/submissions" + ("?acknowledge_missing=1" if acknowledge_missing else "")
        endpoint = urlsplit(BASE_URL + path)
        if (endpoint.scheme, endpoint.netloc, endpoint.path) != (
            "https", "frontieror-challenge.com", "/api/v1/main/submissions"
        ):
            raise ApiError("Invalid FrontierOR submission endpoint.")
        if dry_run:
            return {
                "dry_run": True, "endpoint": endpoint.geturl(), "sha256": report["sha256"],
                "bytes": len(data), "multipart_bytes": len(body), "problems": sorted(report["python_files"]),
            }
        if round_id is not None:
            self._check_round(round_id)
        return self._request(path, body=body, content_type=content_type)

    def status(self, submission_id: str | None = None, round_id: str | int | None = None) -> dict:
        """Poll a submission, or return the current account, round and quota without an ID."""
        account = self._check_round(round_id) if round_id is not None else None
        if submission_id is None:
            return account if account is not None else self.me()
        return self._request(f"/submissions/{quote(submission_id, safe='')}")


def me() -> dict:
    return FrontierORClient().me()


def pull_round(round_id: str | int | None = None, dest: Path | str | None = None) -> Path | dict:
    return FrontierORClient().pull_round(round_id, dest)


def submit(
    zip_path: Path | str,
    round_id: str | int | None = None,
    *,
    docker_image: str = "python-3.12",
    requirements: str | None = None,
    acknowledge_missing: bool = False,
    dry_run: bool = False,
) -> dict:
    return FrontierORClient().submit(
        zip_path,
        round_id,
        docker_image=docker_image,
        requirements=requirements,
        acknowledge_missing=acknowledge_missing,
        dry_run=dry_run,
    )


def status(submission_id: str | None = None, round_id: str | int | None = None) -> dict:
    return FrontierORClient().status(submission_id, round_id)
