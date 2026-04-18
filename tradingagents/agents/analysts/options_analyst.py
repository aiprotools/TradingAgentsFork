from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_language_instruction,
)
from tradingagents.agents.utils.options_tools import get_options_chain, get_options_metrics


def create_options_analyst(llm):

    def options_analyst_node(state):
        current_date = state["trade_date"]
        instrument_context = build_instrument_context(state["company_of_interest"])

        tools = [get_options_metrics, get_options_chain]

        system_message = (
            "You are an options market analyst. Your task is to analyze the options market "
            "for a specific stock and derive sentiment signals relevant to a BUY, HOLD, or SELL decision. "
            "Start by calling get_options_metrics to get the key summary metrics (Put/Call Ratio, "
            "Implied Volatility, IV Skew, Max Pain), then use get_options_chain to examine specific "
            "strikes and open interest clusters in more detail. "
            "Structure your report around these five areas: "
            "1) Market Sentiment – what does the PCR signal? Bullish, bearish, or neutral? "
            "2) Volatility Expectations – is IV elevated or suppressed? What move is the market pricing in? "
            "3) IV Skew – are traders hedging downside? Does the skew suggest fear or complacency? "
            "4) Max Pain & OI Clusters – where is price likely to gravitate near expiry? "
            "   Which strikes have unusually high open interest that may act as support/resistance? "
            "5) Overall Options Signal – synthesize the above into a clear directional view. "
            "Be specific and actionable. Always state the data date and expiry you are analyzing. "
            "Append a Markdown table at the end summarizing key metrics and their individual signals."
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
            "options_report": report,
        }

    return options_analyst_node
