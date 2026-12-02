import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from app import config
from app.configuration import ConfigurationLoader
from app.templates.detection import create_classifier
from app.assignment.rules import select_round_robin
from app.components.interfaces import Extractor
from app.extraction.component_setup import create_configured_extractor
from app.processing.messages import MessageProcessor
from app.processing.recovery import RecoveryService
from app.runtime import ProcessLock
from app.storage.assignments import AssignmentRepository
from app.storage.database import Database
from app.storage.messages import MessageRepository
from app.storage.orders import OrderRepository
from app.storage.recovery import RecoveryRepository


@dataclass(frozen=True)
class Application:
    processor: MessageProcessor
    orders: OrderRepository
    recovery: RecoveryService
    startup_report: dict


@asynccontextmanager
async def open_application(
    database_path: Path, *, extractor: Extractor | None = None, monitor=None
):
    database_path = Path(database_path).resolve()

    if not database_path.is_file():
        raise FileNotFoundError(
            f"База не найдена: {database_path}. Сначала примени миграции"
        )

    with ProcessLock(database_path):
        database = Database(database_path, config.DATABASE_TIMEOUT)

        executor = None

        try:
            configuration = ConfigurationLoader()
            classifier = create_classifier(configuration)

            def route(text: str) -> str:
                return configuration.resolve_pipeline(classifier.classify(text))

            pipeline = configuration.get_pipeline("free_form")
            collector = configuration.get_component(
                "context_collectors", pipeline["processing"]["context_collector"]
            )
            messages = MessageRepository(
                database.sessions,
                config.MESSAGE_MAX_ATTEMPTS,
                initial_wait_seconds=collector["initial_wait_seconds"],
                continuation_wait_seconds=collector["continuation_wait_seconds"],
                max_wait_seconds=collector["max_wait_seconds"],
                classify=route,
            )

            orders = OrderRepository(database.sessions)

            selection_rule = partial(
                select_round_robin, cutoff_minutes=config.ASSIGNMENT_CUTOFF_MINUTES
            )

            assignments = AssignmentRepository(database.sessions, selection_rule)

            recovery_repository = RecoveryRepository(
                database.sessions,
                max_attempts=config.MESSAGE_MAX_ATTEMPTS,
                retry_delay_seconds=config.MESSAGE_RETRY_DELAY_SECONDS,
            )

            test_extractor = extractor
            if extractor is None:
                extractor = create_configured_extractor("free_form")

            standard_extractor = create_configured_extractor("standard_template")
            if test_extractor is None:
                nonstandard_extractor = create_configured_extractor(
                    "nonstandard_template"
                )
            else:
                nonstandard_extractor = test_extractor

            if monitor is not None:
                messages = monitor.wrap_messages(messages, route)
                orders = monitor.wrap_orders(orders)
                assignments = monitor.wrap_assignments(assignments)

                def observed(kind, component):
                    name = configuration.get_pipeline(kind)["processing"]["extractor"]
                    return monitor.wrap_extractor(kind, name, component)

                extractor = observed("free_form", extractor)
                standard_extractor = observed("standard_template", standard_extractor)
                nonstandard_extractor = observed(
                    "nonstandard_template", nonstandard_extractor
                )

            executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="order_extraction"
            )

            processor = MessageProcessor(
                messages=messages,
                orders=orders,
                assignments=assignments,
                extractor=extractor,
                executor=executor,
                classify=route,
                standard_extractor=standard_extractor,
                nonstandard_extractor=nonstandard_extractor,
            )

            recovery = RecoveryService(
                repository=recovery_repository,
                orders=orders,
                assignments=assignments,
                processor=processor,
                batch_size=config.RECOVERY_BATCH_SIZE,
            )

            startup_report = await recovery_repository.restore_interrupted()

            yield Application(
                processor=processor,
                orders=orders,
                recovery=recovery,
                startup_report=startup_report,
            )

        finally:
            try:
                if executor is not None:
                    await asyncio.to_thread(executor.shutdown, wait=True)
            finally:
                await database.close()
