from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_language_instruction,
    get_news,
)
from tradingagents.agents.utils.product_tools import get_google_trends, get_sec_revenue_segments


def create_product_analyst(llm):

    def product_analyst_node(state):
        current_date = state["trade_date"]
        instrument_context = build_instrument_context(state["company_of_interest"])

        tools = [get_google_trends, get_sec_revenue_segments, get_news]

        system_message = (
            "You are a product and business analyst. Your task is to assess the product-level "
            "health and competitive position of a company to inform a trading decision. "
            "Use all three tools: "
            "1) get_google_trends – search for the company name to gauge consumer interest trends. "
            "   Rising interest supports bullish sentiment; declining interest may signal weakening demand. "
            "2) get_sec_revenue_segments – retrieve annual revenue figures and any business segment "
            "   breakdowns from SEC EDGAR filings. Identify which segments are growing or shrinking. "
            "3) get_news – search for recent product launches, recalls, competitive threats, "
            "   partnerships, regulatory actions, or other product-level events. "
            "   Use queries like '<company> product launch', '<company> recall', '<company> competition'. "
            "Structure your report around: "
            "1) Consumer Demand – Google Trends trajectory, rising/falling interest, related search topics "
            "2) Revenue Segment Breakdown – which products or divisions drive growth? Which are declining? "
            "3) Recent Product Events – launches, recalls, competitive moves, regulatory actions "
            "4) Competitive Position – market share signals from news and trends data "
            "5) Product-Level Trading Signal – synthesize findings into a directional view (bullish/bearish/neutral) "
            "Be specific and cite concrete data points. "
            "Append a Markdown table at the end summarizing key product signals and their implications."
            + get_language_instruction()
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " If you or any other assistant has the FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** or deliverable,"
                    " prefix your response with FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** so the team knows to stop."
                    " You have access to the following tools: {tool_names}.\n{system_message}"
                    "For your reference, the current date is {current_date}. {instrument_context}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([t.name for t in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_context=instrument_context)

        chain = prompt | llm.bind_tools(tools)
        result = chain.invoke(state["messages"])

        report = ""
        if len(result.tool_calls) == 0:
            report = result.content

        return {
            "messages": [result],
            "product_report": report,
        }

    return product_analyst_node
