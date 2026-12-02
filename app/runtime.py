import os
from pathlib import Path

from filelock import Timeout, UnixFileLock, WindowsFileLock


class ApplicationAlreadyRunningError(RuntimeError):
    pass


class ProcessLock:
    def __init__(self, database_path: Path):
        self.path = Path(database_path).resolve().with_suffix(".db.lock")

        lock_class = WindowsFileLock if os.name == "nt" else UnixFileLock

        self.lock = lock_class(str(self.path), timeout=0)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)

        try:
            self.lock.acquire()
        except Timeout as error:
            raise ApplicationAlreadyRunningError(
                "Другой экземпляр приложения уже работает с этой базой."
            ) from error

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.lock.release()
        return False
