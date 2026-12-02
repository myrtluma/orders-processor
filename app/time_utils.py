from datetime import datetime, timedelta, timezone


MOSCOW_TIMEZONE = timezone(timedelta(hours=3))


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def to_database_datetime(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("Дата должна содержать часовой пояс")

    return value.astimezone(timezone.utc).replace(tzinfo=None)


def from_database_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def to_moscow_datetime(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("Дата должна содержать часовой пояс")

    return value.astimezone(MOSCOW_TIMEZONE)
