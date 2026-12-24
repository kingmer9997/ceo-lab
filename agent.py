from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from tools import DOMAIN_TOOLS

SYSTEM_PROMPT = (
    "한국어로 답변하세요. 데이터 조회·계산·변경 요청은 해당 도구를 사용하세요. "
    "ID나 필수 입력이 빠지면 확인 질문을 하세요. 명시적으로 입력한 ID나 값을 임의로 "
    "바꾸지 마세요. 요청한 변경 도구는 한 번만 호출하세요. "
    "실행 결과를 받으면 답하고, 실패한 도구를 같은 입력으로 반복하지 마세요. "
    "변경 도구가 실패하면 값을 바꾸거나 중간 단계를 대신 실행하지 말고 실패 이유만 보고하세요."
)


# 에이전트를 만들어 돌려주는 함수. model을 안 넣으면 기본값은 None(없음)
def build_agent(model=None):
    # tools.py의 함수 세 개를 하나씩 꺼내, 모델이 쓸 수 있는 Tool로 바꿔 목록에 담는다
    tools = [tool(function) for function in DOMAIN_TOOLS]
    # 밖에서 받은 모델이 없으면
    if model is None:
        # OpenAI 모델을 준비한다. temperature=0은 답이 되도록 일정하게 나오게 하는 설정
        model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    # 모델에게 "이런 도구들을 쓸 수 있어"라고 알려 준다
    model_with_tools = model.bind_tools(tools)

    # [모델 노드] state에는 지금까지의 대화가 들어 있다
    def call_model(state: MessagesState):
        # 맨 앞에 규칙(SYSTEM_PROMPT)을 놓고, 그 뒤에 대화를 이어 붙인다
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        # 모델에게 보내고 응답을 받는다
        response = model_with_tools.invoke(messages)
        # 응답을 돌려주면 LangGraph가 기존 대화 뒤에 추가한다
        return {"messages": [response]}

    # [갈림길] 다음에 어디로 갈지 정한다
    def choose_next(state: MessagesState):
        # 대화의 마지막 메시지를 꺼낸다. [-1]은 맨 뒤라는 뜻
        last_message = state["messages"][-1]
        # AI의 메시지이고, 그 안에 도구를 쓰겠다는 요청이 있으면
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            # 도구 노드로 간다
            return "tools"
        # 도구 요청이 없으면 답변이 끝난 것이므로 종료한다
        return END

    # 대화를 주고받는 빈 그래프(작업 흐름도)를 만든다
    graph = StateGraph(MessagesState)
    # "model"이라는 이름으로 모델 노드를 넣는다
    graph.add_node("model", call_model)
    # "tools"라는 이름으로 도구를 실제 실행하는 노드를 넣는다
    graph.add_node("tools", ToolNode(tools))
    # 시작하면 먼저 모델로 간다
    graph.add_edge(START, "model")
    # 모델 다음에는 choose_next의 결과에 따라 tools 또는 END로 간다
    graph.add_conditional_edges("model", choose_next, ["tools", END])
    # 도구를 실행했으면 모델로 돌아가 결과를 보고 답하게 한다
    graph.add_edge("tools", "model")
    # 완성된 흐름도를 실행할 수 있는 형태로 만들어 돌려준다
    return graph.compile()