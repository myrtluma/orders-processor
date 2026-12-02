from pathlib import Path

from sqlalchemy import URL, event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


def configure_connection(dbapi_connection, connection_record):
    dbapi_connection.isolation_level = None

    cursor = dbapi_connection.cursor()

    try:
        cursor.execute("PRAGMA foreign_keys = ON")
    finally:
        cursor.close()


def begin_transaction(connection):
    connection.exec_driver_sql("BEGIN")


class Database:
    def __init__(self, path: Path, timeout: float = 30):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)

        url = URL.create(drivername="sqlite+aiosqlite", database=str(self.path))

        self.engine = create_async_engine(url, connect_args={"timeout": timeout})

        event.listen(self.engine.sync_engine, "connect", configure_connection)

        event.listen(self.engine.sync_engine, "begin", begin_transaction)

        self.sessions = async_sessionmaker(bind=self.engine, expire_on_commit=False)

    async def close(self) -> None:
        await self.engine.dispose()
