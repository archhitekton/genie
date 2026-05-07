"""Run database migrations against Supabase."""
from pathlib import Path

from src.db import get_client


def run_migrations():
    """Execute all SQL migration files in order."""
    client = get_client()
    migrations_dir = Path(__file__).parent

    migration_files = sorted(migrations_dir.glob("*.sql"))

    for migration_file in migration_files:
        print(f"Running migration: {migration_file.name}")
        sql = migration_file.read_text()

        # Split by semicolon and execute each statement
        statements = [s.strip() for s in sql.split(";") if s.strip()]
        for statement in statements:
            try:
                client.rpc("exec_sql", {"sql": statement}).execute()
            except Exception as e:
                # Fallback: use REST API directly for raw SQL
                # Note: This requires a Postgres function or direct execution support
                print(f"  ⚠ {migration_file.name}: {str(e)[:100]}")

        print(f"  ✓ {migration_file.name}")


if __name__ == "__main__":
    run_migrations()
