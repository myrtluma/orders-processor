from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from app.time_utils import MOSCOW_TIMEZONE, to_moscow_datetime


@dataclass(frozen=True)
class ManagerShiftData:
    manager_id: int
    manager_name: str
    queue_position: int
    work_date: date
    start_time: time
    end_time: time


@dataclass(frozen=True)
class AssignmentDecision:
    manager_id: int
    manager_name: str
    work_date: date


class NoAvailableManagersError(ValueError):
    pass


def select_round_robin(
    shifts: list[ManagerShiftData],
    last_positions: dict[date, int],
    assignment_datetime: datetime,
    *,
    cutoff_minutes: int,
) -> AssignmentDecision:
    if cutoff_minutes < 0:
        raise ValueError("Ограничение перед концом смены не может быть отрицательным")

    local_datetime = to_moscow_datetime(assignment_datetime)
    today = local_datetime.date()
    tomorrow = today + timedelta(days=1)
    cutoff = timedelta(minutes=cutoff_minutes)

    available_now = []
    starting_later = []
    tomorrow_shifts = []

    for shift in shifts:
        if shift.work_date not in (today, tomorrow):
            continue

        shift_start = datetime.combine(
            shift.work_date, shift.start_time, tzinfo=MOSCOW_TIMEZONE
        )

        shift_end = datetime.combine(
            shift.work_date, shift.end_time, tzinfo=MOSCOW_TIMEZONE
        )

        latest_assignment = shift_end - cutoff

        if latest_assignment < shift_start:
            continue

        if shift.work_date == tomorrow:
            tomorrow_shifts.append(shift)
        elif shift_start <= local_datetime <= latest_assignment:
            available_now.append(shift)
        elif local_datetime < shift_start:
            starting_later.append(shift)

    if available_now:
        candidates = available_now
        work_date = today
    elif starting_later:
        candidates = starting_later
        work_date = today
    elif tomorrow_shifts:
        candidates = tomorrow_shifts
        work_date = tomorrow
    else:
        raise NoAvailableManagersError(
            "Нет подходящих смен сегодня и завтра. "
            "Проверь график и активность менеджеров"
        )

    candidates = sorted(candidates, key=lambda shift: shift.queue_position)

    last_position = last_positions.get(work_date, 0)
    selected = candidates[0]

    for candidate in candidates:
        if candidate.queue_position > last_position:
            selected = candidate
            break

    return AssignmentDecision(
        manager_id=selected.manager_id,
        manager_name=selected.manager_name,
        work_date=work_date,
    )
