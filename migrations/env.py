"""Online migrations for a dedicated PostgreSQL database."""
from alembic import context

from risk.warehouse import engine

with engine().connect() as connection:
    context.configure(connection=connection, version_table="heloc_alembic_version")
    with context.begin_transaction():
        context.run_migrations()
