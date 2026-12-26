from pathlib import Path
from sqlalchemy import create_engine, text

DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "database"
    / "sales.db"
)

engine = create_engine(f"sqlite:///{DB_PATH.as_posix()}")


def sql_agent(question):
    """
    Execute predefined, read-only sales analytics queries.

    This initial implementation does not generate SQL
    directly from arbitrary user input.
    """

    q = question.lower()

    if "revenue" in q or "total sales" in q:
        query = """
            SELECT SUM(quantity * unit_price)
            AS total_revenue
            FROM sales
        """

        with engine.connect() as conn:
            revenue = conn.execute(
                text(query)
            ).scalar()

        return {
            "answer": f"Total sales revenue: ₹{revenue:,.2f}",
            "sources": []
        }

    elif "highest" in q or "top product" in q:
        query = """
            SELECT product,
                   SUM(quantity * unit_price) AS revenue
            FROM sales
            GROUP BY product
            ORDER BY revenue DESC
            LIMIT 1
        """

        with engine.connect() as conn:
            result = conn.execute(text(query)).first()

        if result:
            return {
                "answer": (
                    f"Top product: {result.product}, "
                    f"Revenue: ₹{result.revenue:,.2f}"
                ),
                "sources": []
            }

    return {
        "answer": (
            "I can currently answer questions about "
            "total revenue and the highest-revenue product."
        ),
        "sources": []
    }