import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import URL

from app.config import DATABASE_PATH, DATABASE_TIMEOUT
from app.runtime import ProcessLock
from app.storage.database import Database
from app.storage.models import Base


alembic_config = context.config

if alembic_config.config_file_name is not None:
    fileConfig(alembic_config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = URL.create(drivername="sqlite+aiosqlite", database=str(DATABASE_PATH))

    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    context.configure(
        connection=connection, target_metadata=target_metadata, render_as_batch=True
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    with ProcessLock(DATABASE_PATH):
        database = Database(DATABASE_PATH, DATABASE_TIMEOUT)

        try:
            async with database.engine.connect() as connection:
                await connection.run_sync(do_run_migrations)
        finally:
            await database.close()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
