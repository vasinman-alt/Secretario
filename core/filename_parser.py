from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^\d{2}-\d{2}(?:-\d{2})?$")
LETTER_RE = re.compile(r"[A-Za-zА-Яа-яЁё]")
NON_DIGITS_RE = re.compile(r"\D")
DIGITS_ONLY_RE = re.compile(r"^[\d+()\-\s]+$")


def normalize_phone(value: str) -> str:
    """
    Normalize phone number to a compact international form.

    Examples:
        89990000000 -> +79990000000
        79990000000 -> +79990000000
        9990000000  -> +79990000000
        +7 999 000-00-00 -> +79990000000
    """
    if not value:
        return ""

    text = str(value).strip()
    digits = NON_DIGITS_RE.sub("", text)

    if not digits:
        return ""

    if text.startswith("+"):
        return f"+{digits}"

    if len(digits) == 11 and digits.startswith("8"):
        return f"+7{digits[1:]}"

    if len(digits) == 11 and digits.startswith("7"):
        return f"+{digits}"

    if len(digits) == 10:
        return f"+7{digits}"

    return f"+{digits}"


def _looks_like_date(value: str) -> bool:
    return bool(DATE_RE.fullmatch(value or ""))


def _looks_like_time(value: str) -> bool:
    return bool(TIME_RE.fullmatch(value or ""))


def _parse_datetime(date_str: Optional[str], time_str: Optional[str]) -> Optional[datetime]:
    if not date_str:
        return None

    time_str = time_str or "00:00"

    if time_str.count(":") == 1:
        time_str = f"{time_str}:00"

    raw = f"{date_str} {time_str}"

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue

    return None


@dataclass(frozen=True)
class ParsedCallFilename:
    original_path: str
    filename: str
    stem: str
    extension: str

    date: Optional[str] = None
    time: Optional[str] = None
    datetime: Optional[datetime] = None

    last_name: str = ""
    first_name: str = ""
    full_name: str = ""
    phone: str = ""
    client_name: str = ""

    is_valid: bool = False
    errors: tuple[str, ...] = ()

    @property
    def display_name(self) -> str:
        if self.full_name and self.phone:
            return f"{self.full_name} {self.phone}"
        return self.full_name or self.phone or self.filename

    def keys(self):
        return [field.name for field in fields(self)]

    def values(self):
        return [getattr(self, field.name) for field in fields(self)]

    def items(self):
        return [(field.name, getattr(self, field.name)) for field in fields(self)]

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)

        if self.datetime is not None:
            data["datetime"] = self.datetime.isoformat()
        else:
            data["datetime"] = None

        return data


def parse_call_filename(path: str | Path) -> ParsedCallFilename:
    """
    Parse call filenames without storing or exposing real customer data.

    Expected pattern:
        YYYY-MM-DD_HH-MM_LastName_FirstName_Phone.extension

    Examples:
        2026-11-06_10-15_Ivanov_Ivan_+79990000000.m4a
        2026-11-06_10-15-30_Petrov_Petr_89990000000.wav
    """
    original_path = str(path)
    file_path = Path(original_path)

    filename = file_path.name
    stem = file_path.stem.strip()
    extension = file_path.suffix.lower().lstrip(".")

    errors = []

    if not stem:
        errors.append("empty_filename")

    normalized_stem = re.sub(r"\s+", "_", stem)
    parts = [part for part in normalized_stem.split("_") if part]

    date_str: Optional[str] = None
    time_str: Optional[str] = None

    if parts and _looks_like_date(parts[0]):
        date_str = parts.pop(0)

    if parts and _looks_like_time(parts[0]):
        time_str = parts.pop(0).replace("-", ":")

    phone = ""
    phone_index = None

    for index, part in enumerate(parts):
        if DIGITS_ONLY_RE.fullmatch(part):
            digits = NON_DIGITS_RE.sub("", part)

            if 7 <= len(digits) <= 15:
                phone = normalize_phone(part)
                phone_index = index
                break

        if part.startswith("+"):
            digits = NON_DIGITS_RE.sub("", part)

            if 7 <= len(digits) <= 15:
                phone = normalize_phone(part)
                phone_index = index
                break

    if phone_index is not None:
        parts.pop(phone_index)

    name_parts = []

    for part in parts:
        if not part:
            continue

        if DIGITS_ONLY_RE.fullmatch(part):
            continue

        if LETTER_RE.search(part):
            clean_part = part.replace("-", " ").strip()
            if clean_part:
                name_parts.append(clean_part)

    last_name = ""
    first_name = ""
    full_name = ""

    if len(name_parts) >= 2:
        last_name = name_parts[0]
        first_name = name_parts[1]
        full_name = f"{last_name} {first_name}".strip()
    elif len(name_parts) == 1:
        full_name = name_parts[0]
        last_name = name_parts[0]

    parsed_datetime = _parse_datetime(date_str, time_str)
    client_name = full_name or phone

    is_valid = bool(date_str or phone or full_name)

    if not is_valid:
        errors.append("no_meaningful_metadata")

    return ParsedCallFilename(
        original_path=original_path,
        filename=filename,
        stem=stem,
        extension=extension,
        date=date_str,
        time=time_str,
        datetime=parsed_datetime,
        last_name=last_name,
        first_name=first_name,
        full_name=full_name,
        phone=phone,
        client_name=client_name,
        is_valid=is_valid,
        errors=tuple(errors),
    )


def parse_filename(path: str | Path) -> ParsedCallFilename:
    return parse_call_filename(path)


def parse_file_name(path: str | Path) -> ParsedCallFilename:
    return parse_call_filename(path)


class FilenameParser:
    """Compatibility wrapper for filename parsing."""

    def parse(self, path: str | Path) -> ParsedCallFilename:
        return parse_call_filename(path)


ParsedFilename = ParsedCallFilename
FileNameInfo = ParsedCallFilename

__all__ = [
    "ParsedCallFilename",
    "ParsedFilename",
    "FileNameInfo",
    "FilenameParser",
    "parse_call_filename",
    "parse_filename",
    "parse_file_name",
    "normalize_phone",
]