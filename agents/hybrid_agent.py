from agents.document_agent import document_agent
from agents.sql_agent import sql_agent
from agents.analysis_agent import analysis_agent


def hybrid_agent(question, vector_store):
    """
    Execute both document and database analysis,
    then combine the results.
    """

    document_result = document_agent(
        question,
        vector_store
    )

    sql_result = sql_agent(question)

    return analysis_agent(
        question,
        document_result,
        sql_result
    )