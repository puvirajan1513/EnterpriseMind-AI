from pathlib import Path
from sqlalchemy import create_engine, text

DB_PATH = Path(__file__).resolve().parent / "sales.db"
engine = create_engine(f"sqlite:///{DB_PATH.as_posix()}")

with engine.begin() as conn:
    conn.execute(text("""
        CREATE TABLE IF NOT EXISTS sales (
            id INTEGER PRIMARY KEY,
            product TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            sale_date TEXT NOT NULL
        )
    """))

    count = conn.execute(
        text("SELECT COUNT(*) FROM sales")
    ).scalar_one()

    if count == 0:
        conn.execute(text("""
            INSERT INTO sales
            (product, quantity, unit_price, sale_date)
            VALUES
            ('Laptop', 2, 50000, '2026-01-10'),
            ('Mouse', 10, 500, '2026-01-11'),
            ('Keyboard', 5, 1500, '2026-01-12'),
            ('Monitor', 3, 12000, '2026-01-13')
        """))

print("Database initialized:", DB_PATH)